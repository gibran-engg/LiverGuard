# LiverGuard for Dummies

A plain-English guide to running LiverGuard from start to finish. No programming experience needed: copy each command,
paste it, press Enter, and wait for it to finish before the next one.

For the full technical version, see [HOW_TO_RUN.md](HOW_TO_RUN.md).

> **Important:** LiverGuard is a student research project, **not a medical tool**. It must never be used to decide
> anything about a real person's health.

---

## What does LiverGuard do?

Imagine two separate "guessers":

- **Guesser 1** looks at five **blood test numbers** and guesses one of: *Normal*, *Hepatitis* or *Cirrhosis*.
- **Guesser 2** looks at a **liver ultrasound picture** and guesses one of: *Normal*, *Fatty Liver* or *Cirrhosis*.

A third part, the **consistency check**, looks at both guesses and says whether they agree, disagree, or can't be
compared. It never blends the two into one final answer, because nobody has data where the same person had both
tests. Without that data, there is no honest way to combine them.

You see all of this on a simple web page in your browser.

---

## Words you will see (glossary)

| Word | What it means in plain English |
|---|---|
| **Model** | A "guesser" program that learned patterns from examples |
| **Training** | Teaching the model by showing it thousands of examples with the right answers |
| **Dataset** | The collection of examples (blood records and liver pictures) used for training |
| **Model file / artifact** | The saved result of training: the model's "memory". Training creates it, and the app reads it |
| **Model card** | A small information sheet saved next to each model file: when it was made, how well it did, and its weaknesses |
| **Score** | How strongly the model leans towards each answer. The scores add up to 1. A score is **not** a real chance of having a disease |
| **Highest-scoring class** | The answer the model leans towards most. **Not a diagnosis** |
| **Gap** | How far ahead the top answer is. A small gap means the model is torn between answers |
| **Balanced accuracy** | A fair score card for how often the model was right, which counts rare and common conditions equally (1.0 = perfect, 0.5 = about guessing for two classes) |
| **Test set** | Examples hidden from the model during training, used afterwards to check it honestly |
| **External test** | Pictures from a *different* ultrasound machine, used to check whether the model works beyond what it saw |
| **Python** | The programming language LiverGuard is written in. You install it once |
| **Virtual environment (`.venv`)** | A private box holding LiverGuard's tools, so they don't mix with anything else on your computer |
| **pip** | The installer that downloads the tools Python needs |
| **PyTorch** | The toolkit that runs the picture model |
| **Terminal / PowerShell** | The text window where you type commands |
| **Server / backend / API** | The program running in the background that does the work when you press *Analyse* |
| **Frontend / web page** | The page you see in your browser |
| **localhost / 127.0.0.1** | "This computer": the app runs only on your machine, not on the internet |
| **GPU** | A graphics card. It makes training the picture model much faster, but it is optional |
| **Tests** | Automatic checks that confirm the code still works correctly |

---

## The big picture: the order of things

```
 STEP 1  Install the tools          (once per computer)
    │
 STEP 2  Train the blood model      (about 3 minutes)
    │
 STEP 3  Get a picture model        (train it, or copy one in)
    │
 STEP 4  Start the app              (leave this window open)
    │
 STEP 5  Open the web page and use it
    │
 STEP 6  (optional) Run the automatic checks
```

Steps 1-3 are done **once**. After that, each time you want to use the app, you only do the **"Every time"** part
described at the end.

---

## Before you start: what you need

1. A Windows computer (Mac/Linux also work; small differences are noted).
2. An internet connection (for downloads during setup).
3. About 3 GB of free disk space.
4. **Python 3.11.** Download it from https://www.python.org/downloads/ and run the installer.
   ⚠️ On the first installer screen, **tick "Add python.exe to PATH"**.
5. **Git** from https://git-scm.com/downloads (accept the default options).

### How to open PowerShell (the command window)

Press the **Windows key**, type **PowerShell**, and click **Windows PowerShell**. A blue or black window appears; you
type commands there.

To paste a command: copy it from this guide, then **right-click** inside the PowerShell window. Press **Enter** to run
it.

---

## STEP 1: Install everything (once)

**1a. Download the project.** This creates a folder called `LiverGuard`.
```powershell
git clone https://github.com/gibran-engg/LiverGuard.git
```

**1b. Go into that folder.** Every later command must be run from inside it.
```powershell
cd LiverGuard
```

**1c. Create the private tool box (virtual environment).**
```powershell
py -3.11 -m venv .venv
```

**1d. Switch the tool box on.**
```powershell
.venv\Scripts\Activate.ps1
```
✅ The start of the line now shows **`(.venv)`**. That means it's on.
❗ If you see *"running scripts is disabled"*, run this once, then repeat 1d:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
(Mac/Linux: use `python3.11 -m venv .venv` and `source .venv/bin/activate` instead.)

**1e. Install the tools LiverGuard needs.** This takes a few minutes and shows lots of text.
```powershell
pip install -r requirements.txt
```

**1f. Install PyTorch, the picture-model toolkit.** This is a big download, so be patient.
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
(If you have an NVIDIA graphics card and want faster training, see step 4 of HOW_TO_RUN.md for the GPU version.)

✅ Step 1 is finished when the last command ends without red error text.

---

## STEP 2: Train the blood model (about 3 minutes)

This teaches the blood guesser using 463 real example patients, plus made-up (synthetic) fatty-liver examples, because no real fatty-liver blood records were available.
```powershell
python training/train_blood.py
```

**What you will see:** some lines about cross-validation, then a summary like this:
```
accuracy 0.737 | balanced_acc 0.715 (95% CI 0.56-0.83) | macro_f1 0.664
  Normal     precision 0.78 recall 0.88 n=105
  Fatty Liver precision 0.61 recall 0.35 n=40
  Hepatitis  precision 0.50 recall 0.80 n=5
  Cirrhosis  precision 0.71 recall 0.83 n=6
```

**In plain English:** on 156 test examples it had never seen, the model got:
- 92 of 105 healthy people right,
- 14 of 40 fatty-liver examples right (these are made up, not real patients, and fatty-liver blood often looks
  normal, so this group is hard),
- 4 of 5 hepatitis patients right,
- 5 of 6 cirrhosis patients right.

The hepatitis and cirrhosis groups are tiny, so these numbers could easily change with more data.

✅ The model is now saved in the folder `models\blood\`.
ℹ️ If you run this again, it stops with *"already exists"*. That's a safety feature so you don't lose a model by
accident. To deliberately replace it, add `--overwrite` to the end of the command.

---

## STEP 3: Get a picture (ultrasound) model

Pick **one** option.

### Option A: Train it on a normal computer (slow, but easy)
```powershell
python training/train_ultrasound.py --freeze-backbone --workers 0
```
- The first time, it downloads a ~45 MB starter model from the internet.
- It then prints one line per round of training ("epoch"). Each round takes about **6-9 minutes** without a graphics
  card, and there are up to 15 rounds. It stops early if it stops improving. **Plan for 1-2 hours.**
- You can keep using your computer, but **don't close the window**.

### Option B: Train it with an NVIDIA graphics card (fast: a few minutes)
```powershell
python training/train_ultrasound.py
```

### Option C: You already have a trained picture model from another computer
1. Copy the files `ultrasound_model.pt` and `ultrasound_metrics.json` into the folder `models\ultrasound\`.
2. Create its information sheet (no training happens):
```powershell
python training/train_ultrasound.py --card-only
```

**What the results mean:** at the end you'll see lines like `test ... balanced_acc` and `external_test ...
balanced_acc`. The **external_test** number matters most: it shows how the model does on pictures from a *different
machine*. An earlier full run scored 0.92 on familiar pictures but only **0.52 on the new machine**, which is about
the same as guessing. So the picture model is **not reliable** on new scanners. That's a known, documented weakness.

✅ The model is saved in `models\ultrasound\`.
ℹ️ You can skip Step 3 entirely. The app still works with blood values only; the page just shows the picture model as
"unavailable".

---

## STEP 4: Start the app

```powershell
python -m uvicorn backend.app.main:app
```

✅ It's running when you see a line like:
```
Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

⚠️ **Leave this window open.** The app runs only while this window is open. Each time you press *Analyse*, a short
line appears here; that's normal. It never shows your blood values or pictures.

To **stop** the app later, click in this window and press **Ctrl + C**.

---

## STEP 5: Use the web page

Open your web browser (Chrome, Edge, Firefox…) and go to:

**http://127.0.0.1:8000**

### 5a. Check the model lights (top right)
- 🟢 **blood: ready** / **ultrasound: ready**: the model is loaded.
- 🔴 **unavailable**: that model's file is missing. Hover the mouse over it to see why.

### 5b. Enter blood values (optional)
- Type the five numbers from a blood report: **Albumin, ALP, ALT (SGPT), AST (SGOT), Bilirubin**.
- Next to each box, pick the **unit** printed on the report (for example *g/dL* or *g/L* for albumin). The app
  converts it for you.
- Not measured? Leave the box empty. Only **one** box may be empty.

### 5c. Add an ultrasound picture (optional)
- Click the dashed box, or drag a picture onto it. PNG, JPEG or BMP, up to 10 MB.
- Under **Image type**, choose:
  - **Full ultrasound frame** for a normal picture straight from a scanner, or
  - **Already formatted 224×224 dataset image** if you picked a file from the project's
    `data\dataset\ultrasound\` folder. Those are already cropped, and cropping again would spoil them.

💡 **Just want to try it?** Use a picture from `data\dataset\ultrasound\Normal\` with the second option.

### 5d. Press **Analyse**
You can send blood only, a picture only, or both.

### 5e. Read the results

You get **three boxes**:

**Box 1: Blood model** and **Box 2: Ultrasound model**

| What you see | What it means |
|---|---|
| *VALID OUTPUT* | The model worked normally |
| *INPUT REJECTED* | Something in what you entered was not acceptable; the red box explains what |
| *MODEL UNAVAILABLE* | That model's file is missing (see Step 3) |
| *NOT PROVIDED* | You didn't give this model anything |
| **Highest-scoring class** | What the model leans towards. **This is not a diagnosis** |
| Bars with numbers | How strongly it leans to each answer. **Not** the chance of having a disease |
| "Gap between the top two" | Big gap = clear lean. Small gap = torn between answers |
| Yellow **Warnings** | Things to know, e.g. "a missing value was filled in" or "units were converted". Read them! |
| "Known limitations" | Click to see this model's known weaknesses |

**Box 3: Consistency check**

| What it says | Meaning |
|---|---|
| **Same top class** | Both models lean towards the same answer (Normal, or Cirrhosis) |
| **Models disagree** | One leans to Normal, the other to Cirrhosis |
| **Not directly comparable** | One answer is something the other model can't detect at all (Fatty Liver or Hepatitis) |
| **Only one valid result** | Only one model gave an answer, so there's nothing to compare |
| **No valid result** | Neither model gave an answer |

Even "Same top class" does **not** confirm anything medically. The two models learned from completely different
people.

---

## STEP 6 (optional): Run the automatic checks

These confirm that everything is wired up correctly. Open a **second** PowerShell window, go to the folder and switch
the tool box on:
```powershell
cd LiverGuard
```
```powershell
.venv\Scripts\Activate.ps1
```
Then run:
```powershell
python -m pytest
```
✅ After about 3 minutes it ends with something like **`110 passed, 1 skipped`**. "Skipped" just means a check needed
a file you don't have yet (for example the picture model). That's fine.

---

## Every time you come back later

Steps 1-3 are already done. Each time you want to use the app:

1. Open **PowerShell**.
2. Go to the project folder (if it's in your user folder):
   ```powershell
   cd LiverGuard
   ```
3. Switch the tool box on:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
4. Start the app:
   ```powershell
   python -m uvicorn backend.app.main:app
   ```
5. Open **http://127.0.0.1:8000** in your browser.
6. When you're done, press **Ctrl + C** in the PowerShell window.

---

## Something went wrong?

| What you see | What to do |
|---|---|
| `py` or `python` "is not recognized" | Python isn't installed, or "Add to PATH" wasn't ticked. Reinstall Python 3.11 and tick it |
| `(.venv)` is missing at the start of the line | Run `.venv\Scripts\Activate.ps1` again (needed in every new window) |
| "running scripts is disabled" | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| "No module named ..." | Tool box not switched on, or Step 1e not finished. Activate, then rerun `pip install -r requirements.txt` |
| "already exists. Use --overwrite" | A model is already saved. That's fine; skip this step, or add `--overwrite` to replace it |
| Web page says **"API not reachable"** | The app isn't running. Do Step 4 and keep that window open |
| Web page won't load at all | Check the address is exactly `http://127.0.0.1:8000` and that the Step 4 window is still open |
| "address already in use" | Another copy is running. Close it, or start with `--port 8080` and open `http://127.0.0.1:8080` |
| **ultrasound: unavailable** | No picture model yet (Step 3). After adding one, stop the app (Ctrl + C) and start it again |
| A new model doesn't show up | Restart the app: it only reads models when it starts |
| Picture rejected ("would have been excluded…") | The picture is blank, too dark, too flat or too bright. Try another |
| Blood value rejected ("outside the range…") | Check the number and that you picked the right **unit** |
| Training window looks frozen | Picture training is slow without a graphics card; each round can take 6-9 minutes. Wait |

Still stuck? Look at [HOW_TO_RUN.md](HOW_TO_RUN.md) (technical details) or [progress.txt](progress.txt) (current status).

---

## One more time: what LiverGuard is NOT

- ❌ Not a doctor, and not a medical device.
- ❌ Its scores are not the real chance of having a disease.
- ❌ The picture model does **not** work reliably on pictures from new ultrasound machines.
- ❌ It never combines the two tests into one diagnosis.
- ✅ It is a student research project that shows how such a system could be built, and it is honest about its limits.
