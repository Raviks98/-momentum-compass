# Momentum Compass

Free NSE dashboard: a Leadership Board of sectors and groups, a base-breakout scan (1D and 1W), a market gauge and a quantity planner. Educational only, not investment advice.

## Set up
1. Upload these files to your repository (keep the folder structure).
2. Settings > Pages > Deploy from a branch > `main` / `/docs` > Save.
3. Settings > Actions > General > Workflow permissions > Read and write > Save.
4. Actions > Scan and publish > Run workflow. Wait for it to finish, then open the Pages link.

Group names fill in gradually (80 new stocks per run), so run the workflow a few times on day one.

## Configure
Every threshold is in `config/settings.yaml`. Add extra symbols (one per line) in `config/symbols.txt` to widen the leadership universe.

## Not built yet
1H and 15M scans, trendline breaks, Chart Lab, Results Ledger, Capital Rotation, Rotation Map.
