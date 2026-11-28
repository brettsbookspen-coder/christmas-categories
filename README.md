# Christmas Categories

Scan a book's ISBN barcode with your phone and see **Title by Author** plus the
Christmas category and shelf it belongs on. Nothing is saved.

| Category | Shelf |
|---|---|
| Baby Christmas | Shelf 1aBc |
| Toddler Christmas | Shelf 1bTc |
| Children's Christmas | Shelf 1cCc |
| Y/A Christmas | Shelf 2aYc |
| Christmas Romance | Shelf 3aRc |
| Christmas Fiction | Shelf 4aFc |
| Christmas Mystery | Shelf 5aMc |
| Christmas History | Shelf 6aHc |
| Christmas Classics | Shelf 7aCc |
| Christmas Creations | Shelf 8aCc |
| Needs Review | Hold / Check Cover |

## Files
- `app.py` – Flask server: ISBN lookup (Google Books + Open Library), rules, Claude classifier
- `templates/index.html` – the scanner page
- `Procfile`, `requirements.txt`, `runtime.txt` – deployment

## Environment variables
- `GEMINI_API_KEY` – Google Gemini key (free tier). Powers AI sorting, cover photos and web lookups.
- `GOOGLE_BOOKS_API_KEY` – free, makes book lookups reliable
- `GEMINI_MODEL` (optional) – force a specific Gemini model; otherwise the newest stable Flash model is used
- `ANTHROPIC_API_KEY` (optional, paid) – use Claude instead of Gemini

Open `/status` on the site to check the setup.

## Run locally
```
pip install -r requirements.txt
python app.py
```
Camera scanning needs HTTPS, so test the camera on the deployed site.
