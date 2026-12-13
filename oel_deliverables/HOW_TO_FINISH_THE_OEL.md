# How to finish the OEL (4 steps)

The documents are generated from **your own** data. Until you collect it,
`make_deliverables.py` stops with "Dataset not found", which is on purpose.

## Step 1 - Collect your dataset (about 1-2 hours)

You need:
- **At least 9 real fruits of one type** (e.g. bananas): 3 green, 3 half-ripe, 3 ripe.
  More is better. The training script warns below 8 fruits or below 30 photos per class.
- A white sheet of paper, steady room light.

Option A - hands-free (recommended):

```
python auto_collect.py
```

It asks for fruits U01-U03 (Unripe), S01-S03 (Semi-ripe) and R01-R03 (Ripe) in turn,
counts down, and takes 10 photos per fruit while you slowly turn it in the white box.

Option B - manual:

```
python collect_dataset.py
```

Type the Fruit_ID, lighting and label, then press SPACE for each photo and Q when done.

Rules:
- **One Fruit_ID = one physical fruit.** Never give two fruits the same ID.
- If you photograph the same fruit again a few days later as it ripens, keep its old ID.
- Fill the white box with the fruit; keep your hand and the table out of it.

## Step 2 - Train on your data

```
python train_model.py
```

This writes the real graphs and numbers to `results/` and the model to `models/`.

## Step 3 - Fill in your details

Open `oel_deliverables/oel_details.json` and type your name, registration number,
instructor, fruit type, and so on. Optional: paths to your own photos of the set-up,
the breadboard and an app screenshot (for example `"C:/Users/.../setup.jpg"`).
If you leave them empty, the report says where to add them.

## Step 4 - Build the deliverables

```
python oel_deliverables/make_deliverables.py
```

It creates `Fruit_Ripeness_OEL_Final_Deliverables/` and `Fruit_Ripeness_OEL_Final_Deliverables.zip`
in the project folder, then checks that every file is inside the ZIP and opens.

It refuses to run if:
- `dataset/collected_data.csv` is missing or contains web photos,
- the results are older than the dataset (run `train_model.py` again), or
- the saved model is still the practice web-photo model.

Read the report once before you submit. The numbers are yours, so make sure the
discussion matches what you saw during collection.
