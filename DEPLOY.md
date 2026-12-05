# Deploying FaithfulMed

There are two parts:

| Part | Where | What it serves |
|---|---|---|
| Project page | GitHub Pages | Static page from `site/`: pipeline, results, team, links |
| Live app | Streamlit Community Cloud | `streamlit_app.py`, calling Gemini with the team's key |

GitHub Pages serves only static files. The app needs a Python server and a Gemini key, so it runs on Streamlit Community Cloud.

## 1. Project page (GitHub Pages)

`.github/workflows/pages.yml` builds `site/` with `python site/build.py` and deploys it on every push to `main` that changes the page. You can also run it by hand from the Actions tab.

One-time setup (needs repo admin):

1. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
2. Merge to `main`, or run **Actions → Deploy project page → Run workflow**.

The page will be at `https://break-through-tech.github.io/<repo-name>/`.

Preview locally:

```
python site/build.py
python -m http.server -d _site 8000
```

## 2. Live app (Streamlit Community Cloud)

1. Sign in at https://share.streamlit.io with GitHub. The account needs access to this repo.
2. **Create app → Deploy a public app from GitHub**:
   - Repository: this repo, branch `main`
   - Main file path: `streamlit_app.py`
   - Advanced settings → Python version: 3.12
3. In **Advanced settings → Secrets**, paste:

   ```toml
   GEMINI_API_KEY = "your-key"
   ```

   Never commit this key. `.env` and `.streamlit/secrets.toml` are gitignored.
4. Deploy. On its first start the app builds the MedlinePlus Chroma index from `data/retrieval_docs_medlineplus_chunked.jsonl`. That takes 2,403 embedding calls in batches of 100, about a minute. It runs again only when the server restarts.

Anyone with the link spends the key's quota. To limit that, set the app to private under **Settings → Sharing** and invite viewers.

## 3. Link the page to the app

After the app is live, add its URL so the page shows a **Try the app** button:

1. **Settings → Secrets and variables → Actions → Variables → New repository variable**
   - Name: `STREAMLIT_APP_URL`
   - Value: e.g. `https://faithfulmed.streamlit.app`
2. Re-run **Actions → Deploy project page**.

Without the variable the page shows only **View code**.
