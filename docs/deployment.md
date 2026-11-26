# Deployment (Streamlit Community Cloud)

The repository is ready to deploy as it is:

- the trained models, the dataset and the figures are committed (about 2–3 MB in total);
- `app.py` is in the repository root, and every path in the code is relative to the file
  locations, so it works on Linux as well as Windows;
- `requirements.txt` holds only the runtime packages, pinned. Each one has a ready-made Linux
  wheel for Python 3.12, so nothing has to compile on the server;
- `.streamlit/config.toml` sets the theme colour.

> **Important:** the models are pickled with scikit-learn 1.9.1 / numpy 2.5.5. If you retrain
> with different package versions, update the pins in `requirements.txt` to match, then commit
> the new `models/` files together with it.

## 1. Create an empty GitHub repository

On github.com click **New repository**. Do **not** add a README, .gitignore or licence; this
project already has them. Copy the repository URL.

## 2. Push the project

The project is published at **https://github.com/pollobnath03/heart-disease-risk-predictor**
(branch `main`). To publish later changes, run in the project folder:

```powershell
git add .
git status                                           # check: no venv/, no proposal.pdf
git commit -m "Describe what changed"
git push                                             # a browser window may ask you to sign in
```

`proposal.pdf` is excluded by `.gitignore` because it contains the team's names and student
IDs. Delete that line in `.gitignore` if you want to publish it.

## 3. Deploy

1. Go to **https://share.streamlit.io** and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository `pollobnath03/heart-disease-risk-predictor` · Branch `main` · Main file path `app.py`. Choose an app URL,
   e.g. `heart-risk-demo.streamlit.app`.
4. **Advanced settings → Python version: 3.12** (the pinned packages need 3.11 or newer).
5. Click **Deploy**. The first build takes a few minutes; every later push to `main`
   redeploys automatically.

## Notes

- Free apps go to sleep after a period without visitors. The next visitor clicks a button and
  waits about a minute.
- To change the Python version later, delete the app and deploy it again.
- If a build fails, open **Manage app** (bottom right of the app) to read the log.
