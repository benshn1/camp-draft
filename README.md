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
3. `human.py` (a human nose was found): the proven human half in `human_half.json` (straight columns, eyes, brow, nose wedge, lips, jaw, big skull cells) is bent until its proportions and colors match the model.
4. `general.py` (masks, skulls, hoods, animals): even columns and rows around the head, small cells at the face and big ones behind. The nodes then slide along the surface until the flat cells fit it and follow its edges and colors.
5. `shell.py`: shared straight lines, no short beams, flat closed bottom, one connected shell. `check()` counts open edges, loose parts and short lines.
6. `base.py`: the profile. The contour may slope; inside it there are only horizontal and vertical lines, at least 6 cm apart, and every exit sits on a line.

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
