"""
Christmas Categories - scan a book's ISBN barcode and find out which
Christmas shelf it belongs on.

Flow:
  1. Phone camera scans ISBN-13 barcode (in index.html).
  2. /api/classify looks the ISBN up (Google Books, then Open Library).
  3. Quick rules handle the obvious cases (famous classics, no Christmas
     connection at all).
  4. Everything else goes to Claude with the shelf-sorting prompt.
  5. The shelf code always comes from the SHELVES table below, so it can
     never be misspelled.

Nothing is saved. No database, no inventory.
"""

import os
import re
from typing import Literal

import anthropic
import requests
from flask import Flask, jsonify, render_template, request
from pydantic import BaseModel

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Categories -> shelf codes (Bin Number = Shelf Name)
# ---------------------------------------------------------------------------
SHELVES = {
    "Baby Christmas": "Shelf 1aBc",
    "Toddler Christmas": "Shelf 1bTc",
    "Children's Christmas": "Shelf 1cCc",
    "Y/A Christmas": "Shelf 2aYc",
    "Christmas Romance": "Shelf 3aRc",
    "Christmas Fiction": "Shelf 4aFc",
    "Christmas Mystery": "Shelf 5aMc",
    "Christmas History": "Shelf 6aHc",
    "Christmas Classics": "Shelf 7aCc",
    "Christmas Creations": "Shelf 8aCc",
}
NEEDS_REVIEW = "Needs Review"
HOLD_SHELF = "Hold / Check Cover"

CategoryName = Literal[
    "Baby Christmas",
    "Toddler Christmas",
    "Children's Christmas",
    "Y/A Christmas",
    "Christmas Romance",
    "Christmas Fiction",
    "Christmas Mystery",
    "Christmas History",
    "Christmas Classics",
    "Christmas Creations",
    "Needs Review",
]

# Universally recognized classics -> always "Christmas Classics"
CLASSIC_TITLES = [
    "a christmas carol",
    "the nutcracker",
    "polar express",
    "how the grinch stole christmas",
    "the night before christmas",
    "twas the night before christmas",
    "'twas the night before christmas",
    "a visit from st. nicholas",
    "a visit from saint nicholas",
    "the gift of the magi",
    "yes, virginia",
    "the little match girl",
    "rudolph the red-nosed reindeer",
    "the best christmas pageant ever",
    "a charlie brown christmas",
    "miracle on 34th street",
    "the snowman",  # Raymond Briggs
    "a child's christmas in wales",
    "the year without a santa claus",
    "the story of holly and ivy",
    "the father christmas letters",
    "letters from father christmas",
    "the christmas story",  # Luke 2 retellings
    "the little drummer boy",
    "frosty the snowman",
    "the elves and the shoemaker",
    "the fir tree",
]

# Category-romance imprints: these are always romance, even with sparse info
ROMANCE_PUBLISHERS = re.compile(
    r"harlequin|mills\s*&?\s*boon|love inspired|hqn|carina|silhouette|mira books|"
    r"canary street|avon impulse|forever \(grand central\)|zebra|"
    r"hallmark publishing|entangled",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Book lookup
# ---------------------------------------------------------------------------
HTTP_TIMEOUT = 8


def clean_isbn(raw: str) -> str:
    return re.sub(r"[^0-9Xx]", "", raw or "").upper()


def lookup_google_books(isbn: str) -> dict | None:
    params = {"q": f"isbn:{isbn}"}
    key = os.environ.get("GOOGLE_BOOKS_API_KEY")
    if key:
        params["key"] = key
    r = requests.get(
        "https://www.googleapis.com/books/v1/volumes", params=params, timeout=HTTP_TIMEOUT
    )
    r.raise_for_status()
    items = r.json().get("items") or []
    if not items:
        return None
    info = items[0].get("volumeInfo", {})
    return {
        "title": info.get("title", ""),
        "subtitle": info.get("subtitle", ""),
        "authors": info.get("authors", []),
        "publisher": info.get("publisher", ""),
        "description": info.get("description", ""),
        "categories": info.get("categories", []),
        "pageCount": info.get("pageCount") or "",
        "printType": info.get("printType", ""),
        "maturityRating": info.get("maturityRating", ""),
        "publishedDate": info.get("publishedDate", ""),
        "cover": (info.get("imageLinks") or {}).get("thumbnail", "").replace("http://", "https://"),
    }


def lookup_open_library(isbn: str) -> dict | None:
    r = requests.get(
        "https://openlibrary.org/api/books",
        params={"bibkeys": f"ISBN:{isbn}", "format": "json", "jscmd": "data"},
        timeout=HTTP_TIMEOUT,
    )
    r.raise_for_status()
    data = r.json().get(f"ISBN:{isbn}")
    if not data:
        return None
    desc = ""
    # "data" view has no description; try the edition record for one + format
    fmt = ""
    try:
        ed = requests.get(f"https://openlibrary.org/isbn/{isbn}.json", timeout=HTTP_TIMEOUT).json()
        d = ed.get("description", "")
        desc = d.get("value", "") if isinstance(d, dict) else d
        fmt = ed.get("physical_format", "")
    except Exception:
        pass
    return {
        "title": data.get("title", ""),
        "subtitle": data.get("subtitle", ""),
        "authors": [a.get("name", "") for a in data.get("authors", [])],
        "publisher": ", ".join(p.get("name", "") for p in data.get("publishers", [])),
        "description": desc,
        "categories": [s.get("name", "") for s in data.get("subjects", [])][:25],
        "pageCount": data.get("number_of_pages") or "",
        "printType": fmt or "BOOK",
        "maturityRating": "",
        "publishedDate": data.get("publish_date", ""),
        "cover": (data.get("cover") or {}).get("medium", ""),
    }


def lookup_book(isbn: str) -> dict | None:
    google = None
    try:
        google = lookup_google_books(isbn)
    except Exception as e:
        app.logger.warning("Google Books lookup failed: %s", e)
    openlib = None
    # Open Library is a fallback, and also fills in gaps (subjects, format)
    if not google or not google.get("description") or not google.get("categories"):
        try:
            openlib = lookup_open_library(isbn)
        except Exception as e:
            app.logger.warning("Open Library lookup failed: %s", e)
    if not google:
        return openlib
    if openlib:
        for k in ("description", "subtitle", "publisher", "pageCount", "cover"):
            if not google.get(k) and openlib.get(k):
                google[k] = openlib[k]
        google["categories"] = list(dict.fromkeys(google["categories"] + openlib["categories"]))
        if openlib.get("printType") and openlib["printType"] != "BOOK":
            google["printType"] = f'{google["printType"]} / {openlib["printType"]}'
    return google


# ---------------------------------------------------------------------------
# Rules (run before the LLM)
# ---------------------------------------------------------------------------
def all_text(book: dict) -> str:
    return " ".join(
        [
            book.get("title", ""),
            book.get("subtitle", ""),
            book.get("publisher", ""),
            book.get("description", ""),
            " ".join(book.get("categories", [])),
        ]
    )


def rule_classify(book: dict) -> dict | None:
    """Return a result for the dead-obvious cases, or None to let the AI decide.

    Every scanned book is assumed to belong on the display, so rules never
    send a book to Needs Review.
    """
    title = f'{book.get("title", "")} {book.get("subtitle", "")}'.lower().replace("’", "'")
    for classic in CLASSIC_TITLES:
        if classic in title:
            return {
                "category": "Christmas Classics",
                "reason": "A universally recognized Christmas classic.",
            }
    if ROMANCE_PUBLISHERS.search(book.get("publisher", "")):
        return {
            "category": "Christmas Romance",
            "reason": f'Published by {book["publisher"]}, a romance imprint.',
        }
    return None


def rule_fallback(book: dict) -> dict:
    """Used only when the AI is unavailable (no API key / API error)."""
    text = all_text(book).lower()
    pages = book.get("pageCount") or 0
    try:
        pages = int(pages)
    except (TypeError, ValueError):
        pages = 0
    note = " (keyword rules - AI unavailable)"
    if "board book" in text or "board_book" in text:
        cat = "Baby Christmas"
    elif any(w in text for w in ["cookbook", "cooking", "baking", "recipes", "crafts", "decorating", "diy"]):
        cat = "Christmas Creations"
    elif any(w in text for w in ["young adult", "teen"]):
        cat = "Y/A Christmas"
    elif "juvenile" in text or "picture book" in text or "children" in text:
        cat = "Toddler Christmas" if 0 < pages <= 48 else "Children's Christmas"
    elif "romance" in text or "love story" in text:
        cat = "Christmas Romance"
    elif any(w in text for w in ["mystery", "thriller", "detective", "suspense", "whodunit", "crime"]):
        cat = "Christmas Mystery"
    elif "fiction" in text:
        cat = "Christmas Fiction"
    elif text.strip():
        # Adult non-fiction of any kind (history, local, nature, music...)
        cat = "Christmas History"
    else:
        return {"category": NEEDS_REVIEW, "reason": "Not enough information to choose a shelf."}
    return {"category": cat, "reason": "Best guess from the book's genre" + note}


# ---------------------------------------------------------------------------
# LLM classification (Claude)
# ---------------------------------------------------------------------------
PROMPT = """You are a bookstore shelf-sorting assistant for a store in Pendleton, Oregon.

IMPORTANT CONTEXT: Every book scanned with this app has ALREADY been chosen by staff for the store's Christmas / holiday / seasonal display. Your job is NOT to decide whether the book is "Christmas enough." Your job is only to pick which of the 10 shelves below it goes on. A book belongs on the display even if its description never mentions Christmas - for example:
- winter, snow, arctic, polar, cold-weather, or animal books
- cozy, family, faith, or seasonal books of any kind
- local / regional books (Pendleton, the Pendleton Round-Up, Eastern Oregon, the Pacific Northwest, the Old West, ranching, rodeo)
- romance with no holiday keyword (e.g. a mass-market Harlequin)

SHELVES (pick EXACTLY ONE - never invent a new category):

1. "Baby Christmas" - board books for babies/infants ages 0-2
2. "Toddler Christmas" - illustrated picture books for ages 2-5 (most hardcover/paperback picture books, roughly 24-48 pages)
3. "Children's Christmas" - early readers, chapter books, middle-grade novels, and kids' non-fiction for ages 6-12
4. "Y/A Christmas" - young adult / teen books ages 13-18
5. "Christmas Romance" - adult romance and love stories of any kind (category romance, Harlequin, Hallmark-style, romantic suspense, inspirational romance)
6. "Christmas Fiction" - adult fiction that isn't mainly romance or mystery (general, literary, family, western, historical, faith fiction, short-story collections)
7. "Christmas Mystery" - mysteries, cozy whodunits, suspense, crime, thrillers
8. "Christmas History" - ALL adult non-fiction that isn't a cookbook/craft book: history, traditions, folklore, music, faith, local and regional history (e.g. the Pendleton Round-Up), nature, animals, photography, memoir, essays, gift books
9. "Christmas Classics" - universally recognized classic stories (A Christmas Carol, The Nutcracker, The Polar Express, How the Grinch Stole Christmas, 'Twas the Night Before Christmas, The Gift of the Magi, etc.) - this wins over age and genre
10. "Christmas Creations" - cookbooks, baking, crafts, knitting/sewing, decorating, DIY, activity and coloring books

HOW TO DECIDE:
- First decide the AUDIENCE (baby, young child, older child, teen, adult), then the GENRE.
- Use everything you have: the metadata below AND your own knowledge of the title, author, publisher, and series. Publisher and imprint are strong clues (Harlequin, Love Inspired, Mills & Boon, Avon = romance; Little Golden Books, picture-book imprints = Toddler; Scholastic chapter books = Children's).
- Clues for kids' books: "Board book" = Baby. "Juvenile Fiction"/"Juvenile Nonfiction" with under ~48 pages = Toddler; longer = Children's. BISAC codes starting JUV = children's, YAF = young adult.
- When unsure between two shelves, choose the more likely one and say so briefly in the reason. A best guess is far more useful than "Needs Review".

"Needs Review" is a LAST RESORT. Use it ONLY when there is truly nothing to go on: no usable title, or a title so generic that even the audience (child vs. adult) cannot be guessed. Never use it just because Christmas isn't mentioned, because the book is winter-themed, or because the description is missing.

BOOK METADATA:
Title: {title}
Subtitle: {subtitle}
Authors: {authors}
Publisher: {publisher}
Description: {description}
Subjects/BISAC: {categories}
Page Count / Format: {pageCount} / {printType}
Maturity Rating: {maturityRating}
Published: {publishedDate}

Return the clean book title, the primary author, the exact category name, and one short sentence explaining why."""


class Classification(BaseModel):
    title: str
    author: str
    category: CategoryName
    reason: str


_client = None


def get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def model_name() -> str:
    return os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")


def llm_classify(book: dict) -> dict:
    prompt = PROMPT.format(
        title=book.get("title") or "(unknown)",
        subtitle=book.get("subtitle") or "(none)",
        authors=", ".join(book.get("authors") or []) or "(unknown)",
        publisher=book.get("publisher") or "(unknown)",
        description=(book.get("description") or "(none)")[:4000],
        categories="; ".join(book.get("categories") or []) or "(none)",
        pageCount=book.get("pageCount") or "(unknown)",
        printType=book.get("printType") or "(unknown)",
        maturityRating=book.get("maturityRating") or "(unknown)",
        publishedDate=book.get("publishedDate") or "(unknown)",
    )
    response = get_client().beta.messages.parse(
        model=model_name(),
        max_tokens=4000,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_format=Classification,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        raise RuntimeError(f"No classification returned (stop_reason={response.stop_reason})")
    out = response.parsed_output
    return {"title": out.title, "author": out.author, "category": out.category, "reason": out.reason}


WEB_LOOKUP_PROMPT = """Search the web for the book with ISBN {isbn}. Check bookseller or library listings for that exact ISBN.

If you find it, reply in plain text with these lines:
Title:
Author:
Publisher:
Format (board book, picture book, paperback, mass market, etc.):
Page count:
Audience (baby, young children, middle grade, teen, adult):
Genre:
Short description:

If you cannot find a listing for this exact ISBN, reply with exactly: NOT FOUND
Do not guess a title you did not find."""


def web_lookup(isbn: str) -> dict | None:
    """Last-resort lookup when Google Books and Open Library have nothing.

    Uses Claude's web search tool, so it costs a little more - it only runs
    for books the free databases don't know.
    """
    messages = [{"role": "user", "content": WEB_LOOKUP_PROMPT.format(isbn=isbn)}]
    tools = [{"type": "web_search_20260209", "name": "web_search", "max_uses": 3}]
    response = None
    for _ in range(3):  # continue if the server pauses a long search turn
        response = get_client().messages.create(
            model=model_name(),
            max_tokens=4000,
            output_config={"effort": "low"},
            tools=tools,
            messages=messages,
        )
        if response.stop_reason != "pause_turn":
            break
        messages = messages + [{"role": "assistant", "content": response.content}]
    if response is None or response.stop_reason == "refusal":
        return None
    text = "\n".join(b.text for b in response.content if b.type == "text").strip()
    if not text or "NOT FOUND" in text.upper():
        return None

    def field(name: str) -> str:
        m = re.search(rf"^\W*{name}\W*:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
        return m.group(1).strip().strip("*").strip() if m else ""

    title = field("Title")
    if not title:
        return None
    author = field("Author")
    return {
        "title": title,
        "subtitle": "",
        "authors": [author] if author else [],
        "publisher": field("Publisher"),
        "description": text[:4000],
        "categories": [g for g in (field("Genre"), field("Audience")) if g],
        "pageCount": field("Page count"),
        "printType": field(r"Format[^:]*"),
        "maturityRating": "",
        "publishedDate": "",
        "cover": "",
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/classify", methods=["POST"])
def classify():
    isbn = clean_isbn((request.get_json(silent=True) or {}).get("isbn", ""))
    if len(isbn) not in (10, 13):
        return jsonify({"error": "That doesn't look like an ISBN. Try scanning again."}), 400

    book = lookup_book(isbn)
    found_by = "book databases"
    if (not book or not book.get("title")) and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            book = web_lookup(isbn)
            found_by = "web search"
        except Exception as e:
            app.logger.exception("Web lookup failed: %s", e)
    if not book or not book.get("title"):
        return jsonify(
            {
                "isbn": isbn,
                "title": "Unknown Book",
                "author": "Unknown Author",
                "category": NEEDS_REVIEW,
                "shelf": HOLD_SHELF,
                "reason": "No listing found for this ISBN anywhere. Check the cover.",
            }
        )

    title = book["title"]
    author = (book.get("authors") or ["Unknown Author"])[0]

    result = rule_classify(book)
    source = "rules"
    if result is None:
        if os.environ.get("ANTHROPIC_API_KEY"):
            try:
                result = llm_classify(book)
                source = "ai"
                # keep clean title/author from the AI if it gave one
                title = result.get("title") or title
                author = result.get("author") or author
            except Exception as e:
                app.logger.exception("Claude classification failed: %s", e)
                result = rule_fallback(book)
        else:
            result = rule_fallback(book)

    category = result["category"].strip()
    shelf = SHELVES.get(category, HOLD_SHELF)
    if category not in SHELVES:
        category = NEEDS_REVIEW

    return jsonify(
        {
            "isbn": isbn,
            "title": title,
            "author": author,
            "category": category,
            "shelf": shelf,
            "reason": result.get("reason", ""),
            "cover": book.get("cover", ""),
            "source": source,
            # what the app saw - shown under "Details" to help spot bad data
            "details": {
                "found_by": found_by,
                "publisher": book.get("publisher", ""),
                "subjects": "; ".join(book.get("categories") or [])[:300],
                "pages": book.get("pageCount", ""),
                "format": book.get("printType", ""),
                "sorted_by": "AI" if source == "ai" else "rules",
            },
        }
    )


@app.route("/health")
def health():
    return "ok"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
