# Camp Draft (בניה מחנאית)

Upload a reference model (USDZ, or GLB / OBJ / STL / PLY) and get:

| File in the zip | What it is |
|---|---|
| `head.3ds` | **The result**: simplified, closed, colored head in real size. Import with **Units = Centimeters**. |
| `base.3ds` | What is built first: the profile (contour + only horizontal and vertical lines) and the exits. |
| `IMPORT_THIS_model_and_draft.3ds` | The same head together with the see-through model. |
| `views_and_exits.png` | Front, side, 3/4 and back views + the exits map. |
| `shell.json` | The half in the camp-sketchup-figures skill format. |
| `build_draft.rb` + `draft_payload.txt` | Optional: builds it in SketchUp as a mirrored half component with profile and exit lines. |

## How it works
1. `load_model.py`: reads the model with its colors, finds its middle, turns the face forward and cuts everything under the chin.
2. `surface.py`: measures how far the surface is, and which color it has, in every direction of one half. The colors are grouped into a few flat zones.
3. A human face: `human.py` recognizes it by its nose, `features.py` finds the eyes, brows, nose, mouth, jaw, hairline and ears of this very model, and `face.py` gives each of them its own row and builds the net along their edges. If the face cannot be read, it is built like a mask and a note says so.
4. `general.py` (masks, skulls, hoods, animals): every row is one exact height, so its exits start on one horizontal line and their tips are joined by one. The rows sit where the face needs them; the columns bend along eyes, mouth, colors and the edge of a hood. In a model of one color the eyes, mouth and nose hole are found as hollows and get their own color, and a face inside a hood becomes a mask. Even squares come last. A mask inside a hood is read by `plates.py`: it finds the edges of the brow, nose, cheek, lip and chin plates and builds each of them from a few large flat cells.
5. `relief.py`: depth. Eyes lie inside the head and the surface slopes in to them; hair, beards and helmets stand in front of the skin with a real ledge; brows, lips and the rims of a mask stand out a little.
6. `shell.py`: shared straight lines, no short beams, flat closed bottom, one connected shell. `check()` counts open edges, loose parts and short lines.
7. `thin.py` and `base.py`: the exits and the profile. First every exit that shapes nothing goes away: each tip is asked how far the surface would move without it, and details of the face count most. Then every exit gets a place where a horizontal and a vertical line meet: it slides along the surface to the nearest crossing, or a short vertical is put there for as many exits as possible. Inside the contour there are only horizontal and vertical lines. A row covers all its exits, holds on to at least two verticals, and is left open where nothing needs it for a long way. Every corner of the contour is the end of such a line, so nothing hangs in the air.
8. `squares.py`: decides which tips are joined, so the outside is built from squares. It takes a few cells out, weighs every way to fill that hole with squares and triangles, and keeps the best; a triangle is only left where the shape needs one. Lines run along the rows and the verticals where they can, and tips slide a little along their row so they stand above each other. The line inside a square that is not quite flat is hidden in the file. No cell has more than four sides. `net.py` knows what is above, below and beside every tip; `check()` reports `joined` (share of tips with a neighbour on all four sides).

What it does **not** do: horns, crowns, thin parts that stick out, or whole bodies. Those are hand work, or Claude with the skill.

## Run it on your own computer
Needs Python 3.10–3.12.
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Command line without the web page:
```
python -m camp_draft model.usdz -o out_folder --height 223
```

## Online for free (Streamlit Community Cloud)
1. Put this folder in a **public** GitHub repository, with `streamlit_app.py` at the top level.
2. Go to share.streamlit.io, sign in with GitHub, then click **Create app** and choose **Deploy a public app from GitHub**.
3. Pick the repository and branch `main`, and set the main file to `streamlit_app.py`. Under **Advanced settings**, choose Python **3.12**. Click **Deploy**.
4. Share the `….streamlit.app` link. Visitors don't need an account.

The app goes to sleep after a while with no visitors. The next visitor clicks "wake up" and waits about a minute.
