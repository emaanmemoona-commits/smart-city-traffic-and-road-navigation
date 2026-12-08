# Smart City Traffic and Road Navigation

A route-planning simulator for a fictional road network. Choose an origin and
destination, optimize for distance or estimated travel time, compare BFS, DFS,
UCS, and A*, and simulate traffic changes or road closures. Traffic is
simulated; this project does not use live traffic data. The interface uses a
sky-blue palette in both light and dark appearance modes.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit opens the app in your browser. Use the sidebar to choose a route and
change road conditions. The route and map appear side by side on desktop;
expand **Compare all algorithms** below them to compare the search methods.

## Deploy on Streamlit Community Cloud

1. Push this repository, including `app.py` and `requirements.txt`, to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Create an app from this repository, select the branch, and set the main file
   path to `app.py`.
4. Deploy. Streamlit Cloud installs the packages listed in `requirements.txt`.
