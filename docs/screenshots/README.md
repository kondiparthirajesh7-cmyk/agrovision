# Capturing README Screenshots

Use this checklist to capture fresh screenshots of AgroVision after training `mobilenetv2_transfer.keras` (or to inspect empty/batch states locally):

1. Start the app from the project root:
   ```powershell
   .\venv\Scripts\streamlit.exe run app/app.py
   ```
2. Switch light/dark theme via **Settings (⋮) -> Theme -> Choose app theme**.
3. Save the following screenshots into `docs/screenshots/` at `1440x900` (desktop) and `390x844` (mobile devtools check):
   - `diagnose_light.png`: **Diagnose** page in Light mode with a leaf scan, blended Grad-CAM heatmap, confidence gauge, Top-3 bars, and guidance tabs.
   - `diagnose_dark.png`: **Diagnose** page in Dark mode showing sample leaves or localized Hindi/Telugu result + PDF button.
   - `batch_health.png`: **Diagnose -> Batch scan** summary table and overall Field Health Score.
   - `history_gallery.png`: **History** 4-column thumbnail gallery with filters and open scan detail modal.
   - `insights_dashboard.png`: **Insights** KPIs, Hindsight model-learning progress card, disease donut, and feedback accuracy trend.
