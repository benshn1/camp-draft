# Camp Draft (בניה מחנאית)

Upload a reference model (USDZ, or GLB / OBJ / STL / PLY) and get:

| File in the zip | What it is |
|---|---|
| `reference_model.3ds` | The model converted to 3DS, scaled to the head height you chose, face toward −y, middle plane at x = 0. Import into SketchUp with **Units = Centimeters**. |
| `draft_shell.3ds` | First-draft shell (both halves), in the same place as the reference. |
| `build_draft.rb` + `draft_payload.txt` | Builds the draft in SketchUp the camp way: half component + mirrored copy, hidden helper diagonals, and a "Profiles + exits" group. In the Ruby Console: `load 'C:/path/to/build_draft.rb'` |
| `shell.json` | The half in the camp-sketchup-figures skill format, so Claude can keep working on it. |
| `views_and_exits.png` | Front, side, 3/4 and back views + the exits map. |
| `reference_check.png` | Orientation check. |

## How the draft is made (the presentation's steps, by rules)
1. Cut the model with the middle plane (x = 0). Open ends, like an open neck, are closed with straight lines, and holes inside are filled.
2. Simplify the profile, and snap its corners onto nearby grid lines.
3. Add verticals and horizontals at least 6 cm apart. They're dense in the face zone. Behind it, verticals are sparse and every 2nd horizontal stops, giving big bricks at the back and small ones at the face.
4. Merge thin sliver cells into a neighbour.
5. Exits: from every inner node, straight out along x to the outermost surface of the model.
6. Shell: each cell is split into triangles, with cell borders visible and diagonals hidden. It's mirrored to make the other half.

What it does **not** do: design the eyes, brows, nose or jaw, add horns or crests, make a second layer (helmet), or do the final "flow". That's hand work, or Claude with the skill.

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
