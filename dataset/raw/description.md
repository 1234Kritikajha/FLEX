# Free exercise database with images (RepDB free tier)

![Six exercises from the dataset in the flat illustration style](https://cdn.repdb.co/repdb-assets/site/kaggle-preview.webp)

708 gym, bodyweight and stretching exercises, each with flat-style images,
target muscles, equipment, MET values and step-by-step instructions in
English, German and Spanish, as JSON and CSV. This is the free tier of
[RepDB](https://repdb.co/?utm_source=kaggle), an exercise dataset for fitness apps. You can use it for free
in personal and commercial apps, with a visible credit link.

## What's in it

- **708 exercises**: 581 strength, 88 stretching, 19 cardio, 16 olympic lifting and 4 plyometric. 217 need no equipment.
- **1,231 flat illustrations**, 512×512 WebP on a solid background.
  Exercises with movement have a start and a peak pose (523); holds and
  stretches have one image (185).
- **64 equipment types**, most often dumbbell (88 exercises), barbell (76) and kettlebell (68), with
  64 equipment icons in `images/equipment/`.
- **32 muscles**, primary and secondary, as ids such as
  `gluteus_maximus` or `latissimus_dorsi`, with 29 muscle diagrams in
  `images/muscles/`.
- **For every exercise**: names, descriptions, instructions and tips in
  EN/DE/ES, body part, category, mechanic, force type, difficulty (302 beginner, 346 intermediate, 60 advanced),
  training goals, MET, unilateral and bodyweight flags, and tags such as
  `knee_safe` or `no_axial_load`.

## What you can build with it

- The exercise library of a workout or gym app: browse by muscle, equipment or
  difficulty, show both poses, read the steps.
- A simple workout generator: filter by the equipment someone has and the
  muscles they want to train today.
- Calorie estimates: kcal is roughly MET × body weight in kg × hours.
- A German or Spanish version of your app without translating 708 exercises
  yourself.

The [starter notebook](https://www.kaggle.com/code/sergeiargutin/exercise-dataset-starter-notebook) loads both files, charts body parts,
equipment and difficulty, and shows an exercise's images.

## Exercise animations and GIFs (paid)

This free tier is still images only. **RepDB Standard** has 551 of
the 708 exercises as looping animations on a transparent background,
with the same character in every clip, so they sit on a light, dark or
brand-colored screen with no box around them. Each clip is an animated WebP
(960 px), and Standard adds ready-made 512×512 MP4 and GIF copies
on white. The other 157 exercises are static holds and poses with
nothing to animate, so they stay as stills.

[![RepDB Standard: bent-over dumbbell row animation, working muscles highlighted, transparent background](https://huggingface.co/datasets/RepDB/exercise-dataset/resolve/main/premium-samples/bent-over-db-row.webp)](https://repdb.co/exercise-animations/?utm_source=kaggle)

**Paid Standard sample, evaluation only.** Using this clip in production needs
a Standard license; redistribution is not permitted.

[Exercise animations gallery](https://repdb.co/exercise-animations/?utm_source=kaggle) · [Exercise GIFs](https://repdb.co/exercise-gifs/?utm_source=kaggle) · [Prices](https://repdb.co/pricing/?utm_source=kaggle)

## Free vs. paid

The paid bundle dated 2026-11-14 has the same exercises as here.

| | **Free** (this dataset) | [**Stills**](https://repdb.co/pricing/?utm_source=kaggle) | [**Standard**](https://repdb.co/pricing/?utm_source=kaggle) |
|---|---|---|---|
| Price | free | $299 once | $499 once |
| Exercises | 708 | 708 | 708 |
| Images | flat style, solid background, 512×512 WebP | flat + classic; classic on a transparent background with the working muscles highlighted; 1024×1024 WebP | same as Stills |
| Animations | none | none | 551 looping clips: transparent WebP, plus MP4 and GIF copies |
| Muscle heatmap | none | none | front and back body layers, one per muscle |
| Data | JSON + CSV | JSON with a relations graph (alternatives, progressions, regressions) | adds SQLite, TypeScript types and text embeddings |
| Languages | EN/DE/ES | EN/DE/ES/FR | EN/DE/ES/FR |
| Female character | none | add-on, +$59: female classic stills | add-on, +$99: female stills and animations |
| License | in-app use with a visible RepDB credit | use under your own brand, no credit | same as Stills |

One payment, no subscription, and new versions of the bundle you bought at no
extra cost. Examples on light, dark and gradient screens are in the
[fitness app themes guide](https://repdb.co/blog/fitness-app-themes-transparent-exercise-webp/?utm_source=kaggle).

## Coming from ExerciseDB or another exercise API?

These are files, not an API. You download them once and ship them with your
app, so there is no key, no rate limit and nothing to call at runtime. If you
would rather query the data like a database, Standard has the same records as
SQLite.

[ExerciseDB in 2026: versions, prices and alternatives](https://repdb.co/blog/exercisedb-alternatives-2026/?utm_source=kaggle) ·
[Exercise database download (SQLite + JSON)](https://repdb.co/exercise-database/?utm_source=kaggle)

## Files

- `exercises.csv`: one row per exercise, English text. List fields are
  pipe-separated; `equipment` is empty for bodyweight exercises.
- `exercises.json`: the same 708 records as nested JSON (schema v3), with every
  text field in EN, DE and ES.
- `images/flat/`: `{id}-start.webp` + `{id}-peak.webp`, or `{id}-main.webp`
  for single-pose exercises.
- `images/equipment/`: one icon per equipment type, e.g. `ab-wheel.webp`.
- `images/muscles/`: one anatomical diagram per muscle, e.g. `anterior-deltoid.webp`.
- `premium-samples/`: one Standard exercise (classic stills and a 512 px copy
  of its looping animation) and one clip with the female character.
  Evaluation only, not for production use or redistribution.
- `LICENSE-DATA.md`: the free-tier license, full text.
- `ATTRIBUTION.md`: credit lines to copy (Markdown, HTML, plain text).

## Load it

```python
import glob
import pandas as pd

df = pd.read_csv(glob.glob("/kaggle/input/**/exercises.csv", recursive=True)[0])

# dumbbell exercises for the glutes
glutes = df[(df["equipment"] == "dumbbell")
            & df["primary_muscles"].str.contains("gluteus_maximus", na=False)]
print(glutes[["name_en", "difficulty", "image_flat_start"]])
```

## License

RepDB Free Tier License, full text in `LICENSE-DATA.md` (the same text is
[on GitHub](https://github.com/RepDB/exercise-dataset/blob/main/LICENSE-DATA.md)):

- **Free for personal and commercial use inside apps**, websites and research
  projects, with a visible credit: "Exercise data by RepDB (repdb.co)". The
  link may carry `rel="nofollow"`.
- **No redistribution as a dataset or API.** In-app use only.
- **No generative-AI derivation.** The images may not be used as input or
  training material for generative models (image-to-image restyling, style
  transfer, fine-tuning).
- The clips in `premium-samples/` are for evaluation only.

To use it under your own brand without the credit, see
[repdb.co/pricing](https://repdb.co/pricing/?utm_source=kaggle).

## Links

- Starter notebook: https://www.kaggle.com/code/sergeiargutin/exercise-dataset-starter-notebook
- Exercise library, all 708 exercises by equipment: [repdb.co/exercises](https://repdb.co/exercises/?utm_source=kaggle)
- Exercise animations: [repdb.co/exercise-animations](https://repdb.co/exercise-animations/?utm_source=kaggle)
- Prices: [repdb.co/pricing](https://repdb.co/pricing/?utm_source=kaggle)
- The same free data on GitHub: https://github.com/RepDB/exercise-dataset
- Browsable viewer: https://exercise-dataset.com/
