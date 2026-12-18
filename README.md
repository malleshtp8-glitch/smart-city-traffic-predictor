# Smart City Traffic Predictor

Flask dashboard for city-area traffic samples, congestion predictions, junction estimates, route alternatives, and a local rule-based traffic assistant. The assistant is not powered by an LLM. Traffic data and model predictions are demonstrations based on synthetic samples, not verified live forecasts.

## Run the project

### Unique Streamlit command center

Install the project dependencies and run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`. The Streamlit app is an additional polished command-center view; the existing Flask dashboard remains available at `http://127.0.0.1:5000`.

From PowerShell:

```powershell
Set-Location 'C:\Users\Sheetal\Downloads\ai and iad\Smart_City_Traffic_All_Areas_Code_and_Dataset\Smart_City_Traffic_Project'
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` on the host laptop. To access it from another laptop on the same trusted Wi-Fi, run `ipconfig` on the host, then open `http://<host-IPv4-address>:5000` on the other laptop. Allow Python through Windows Firewall on private networks if prompted. This development server is intended for local-network demos, not internet-facing deployment.

The training script compares Random Forest, Decision Tree, and Logistic Regression with three-fold stratified cross-validation. It selects the model with the highest balanced accuracy for predictions and saves the comparison metrics. Run it if the model is missing or after changing the training dataset, then restart Flask:

```powershell
.\.venv\Scripts\python.exe train_model.py
```

## Publish on Render

This project includes a Render Blueprint in `render.yaml`. To publish it:

1. Push this project to a GitHub repository. Keep the repository public only if you are comfortable sharing the source and included synthetic dataset.
2. In Render, choose **New → Blueprint**, connect the repository, and deploy the `render.yaml` service.
3. Wait for the build and open the `onrender.com` URL shown by Render.

The build installs dependencies and trains the model from the included dataset. The generated model and local `.env` are excluded from Git; never commit API keys. TomTom is optional: without `TOMTOM_API_KEY`, the app uses the configured non-TomTom route behavior. To enable it, add the key in the Render service's Environment settings, not in the repository. The app's traffic data and predictions are demonstration estimates, not verified live forecasts.

## Enable live-traffic route estimates

The route finder uses OSRM without live traffic unless a TomTom API key is configured. Get a TomTom Routing API key, then create the local `.env` file from PowerShell:

```powershell
Copy-Item .env.example .env
notepad .env
```

Replace `PASTE_YOUR_KEY_HERE` with your key, save the file, and restart Flask. The route finder will then use TomTom traffic-aware routing, and the map will show TomTom live traffic flow tiles over the area markers. Use the map layer control to toggle the traffic overlay. The selected-route dashboard compares current and free-flow speeds in a bar chart, summarizes the average speed and slower selected area, and highlights areas with live readings on the map; other area markers retain the latest sample labels. The City overview automatically graphs the model's Low/Medium/High predictions for every area in the selected city and provides a plain-language distribution summary. These city-wide estimates use the latest included samples, not live speeds for every area. The congestion predictor fetches live current/free-flow speeds for the selected route areas on startup and selection changes, then refreshes them every five minutes and when the page becomes visible again. Predictions use the current India Standard Time for the selected city; the clock display updates every minute. Vehicle counts and rainfall still come from the latest included synthetic samples. If TomTom cannot be reached, the dashboard reports the error and uses included sample speeds instead. Keep `.env` private and do not share or commit your key.

## API reference

All endpoints are served by the Flask app at `http://127.0.0.1:5000`.

| Method and path | Inputs | Purpose |
|---|---|---|
| `GET /` | None | Serves the dashboard. |
| `GET /api/cities` | None | Lists cities and their areas, road IDs, and coordinates. |
| `GET /api/traffic?city=Bengaluru` | `city` query parameter | Returns the latest traffic sample for each area in the selected city. |
| `POST /api/traffic/live` | JSON: `city`, `road_ids` (one or two IDs) | Fetches TomTom current and free-flow speeds for selected route areas. |
| `GET /api/peak-hours?city=Bengaluru&area=Hebbal` | `city`; optional repeatable `area` | Estimates the busiest hours from historical samples. |
| `POST /api/predict` | JSON: `speed`, `free_flow_speed`, `hour`, `day_of_week`, `rainfall_mm`, `vehicle_count` | Predicts congestion for the submitted values. |
| `POST /api/junction-count` | JSON: `origin_lat`, `origin_lon`, `destination_lat`, `destination_lon` | Estimates mapped junctions on one suggested path between the selected areas. |
| `GET /api/predict-all-cities?city=Bengaluru` | Required `city` query parameter | Predicts congestion for the latest sample at each area in that city. |
| `POST /api/assistant` | JSON: `question`, `city`; optional `origin_area`, `destination_area` | Uses local keyword/rule matching to answer from the selected city's samples and trained model. It does not call an LLM or external AI service. |
| `POST /api/simulate` | JSON: `vehicle_count`, `diverted_percent`, `waiting_minutes` | Estimates the effect of a diversion scenario. |
| `POST /api/routes` | JSON: `origin_lat`, `origin_lon`, `destination_lat`, `destination_lon` | Returns route alternatives. Uses TomTom when `TOMTOM_API_KEY` is configured; otherwise uses OSRM. |

Example request body for a prediction:

```json
{
  "speed": 24,
  "free_flow_speed": 50,
  "hour": 9,
  "day_of_week": 1,
  "rainfall_mm": 0,
  "vehicle_count": 500
}
```

Junction counts are approximate mapped road intersections, not verified traffic-signal counts. API errors are returned as JSON with an `error` field.
