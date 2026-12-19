# Put this on GitHub

The repository already has one commit, authored as **Fares Hisham**. Two steps left: set your email,
then create the repository and push.

---

## 0. Set your email first

The commit carries a placeholder address, because nobody should invent an email for you:

```text
Fares Hisham <CHANGE-ME@users.noreply.github.com>
```

Use your GitHub address. To keep your real email off a public repository, use the noreply one:
**GitHub → Settings → Emails → Keep my email addresses private**. It looks like
`12345678+your-username@users.noreply.github.com`.

```bash
git config user.name  "Fares Hisham"
git config user.email "YOUR-ADDRESS-HERE"
git commit --amend --reset-author --no-edit
git log -1 --format="%an <%ae>"
```

---

## 1. Name and description

**Name:** `dermascan-ai`

**Description:**

```text
Skin lesion screening with transfer learning on HAM10000: cancer / not cancer from a dermoscopy image, with Grad-CAM explanations and a FastAPI web app. AIE231 Neural Networks course project.
```

**Topics:** `deep-learning` `pytorch` `transfer-learning` `ham10000` `skin-cancer` `medical-imaging`
`grad-cam` `fastapi` `computer-vision`

---

## 2. Route A: from the website

1. Open <https://github.com/new>.
2. Name: `dermascan-ai`. Paste the description. Choose **Public**.
3. **Do not** tick "Add a README", ".gitignore" or "licence": this repository already has all three and
   it creates a commit that conflicts with the one you are pushing.
4. Create the repository, then:

```bash
git remote add origin https://github.com/YOUR-USERNAME/dermascan-ai.git
git branch -M main
git push -u origin main
```

Git asks for a password: it wants a **personal access token**, not your account password.
**Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token**,
scope `repo`.

---

## 3. Route B: with the GitHub CLI

```bash
gh repo create dermascan-ai --public --source=. --remote=origin --push \
  --description "Skin lesion screening with transfer learning on HAM10000: cancer / not cancer from a dermoscopy image, with Grad-CAM explanations and a FastAPI web app. AIE231 Neural Networks course project."

gh repo edit --add-topic deep-learning,pytorch,transfer-learning,ham10000,skin-cancer,medical-imaging,grad-cam,fastapi
```

---

## 4. What is not pushed

`.gitignore` keeps out the dataset, `kaggle.json`, checkpoints (`*.pt`), `runs/` and caches. Check
before pushing, it should print nothing:

```bash
git status --short
git ls-files | grep -E "\.pt$|kaggle\.json|^data/" || echo "clean"
```

---

## 5. After the Colab run

When the notebook has filled the results table:

```bash
git add README.md
git commit -m "docs: fill in test-split results from the Colab run"
git push
```

---

## 6. If something goes wrong

- `remote origin already exists`: `git remote set-url origin https://github.com/YOUR-USERNAME/dermascan-ai.git`
- `src refspec main does not match any`: `git branch -M main`
- Push rejected, "fetch first": the GitHub repo was created with a README. Delete it and recreate empty,
  or `git pull --rebase origin main`
- `Support for password authentication was removed`: use a personal access token, section 2.
