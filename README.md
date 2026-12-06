# gnss_forecasting

Do daily GNSS positions, the scatter of 5-minute GNSS positions and broadband seismic envelopes add anything to
catalog-based forecasts of moderate Turkish earthquakes?

The question is fixed in `src/gnss_forecasting/protocol.py`. For a 0.5° grid cell within 100 km of a GNSS station
and an issue day *d*, does an earthquake of magnitude 5 or more (USGS list, `catalog/events_m5_usgs.csv`) have its
epicentre in the cell in the 14 days after *d*? Mainshocks only (Gardner–Knopoff) is the headline variant.
Features use data up to the end of day *d* only.

## Split and rules

- Train 2009–2013, validation 2014–2015, test from 2016 on, by issue day. Windows that cross a boundary carry no
  label.
- Validation is scored once, with every model fixed beforehand, by the rule in the docstring of `protocol.py`:
  rivals plus GNSS against rivals, ROC AUC, against 200 time-slide nulls.
- Nothing is computed on the test years until a freeze is declared.
- The seismic stations in `catalog/held_out_stations.txt` are never requested.

## Layout

    catalog/                   the M >= 5 event list and the held-out stations (see PROVENANCE.md)
    src/gnss_forecasting/
      protocol.py              question, split, validation rule
      fetch_tenv3.py           NGL daily positions and steps
      fetch_kenv.py            NGL 5-minute positions
      fetch_catalog.py         EMSC M >= 3 catalog
      ko_envelopes.py          KOERI vertical broadband, day by day, as 1 Hz band envelopes (--shard K/N)
      labels.py, cube.py       grid cells and labels; daily position cube with step mask
      scatter.py, features.py  sub-daily scatter; GNSS transient, strain and scatter features, catalog rivals
      score.py                 logistic models, leave one train year out, time-slide null
      completeness.py          EMSC completeness and magnitude consistency by year and area
      etas_rival.py            ETAS features as a rival for the M >= 5 question
      etas_contrast.py         do the features beat ETAS on where M >= 3.5 events fall (labels from etas_forecasting)
      areas.py, stack.py       tectonic areas; superposed-epoch stacks with placebo-checked nulls
      deep/                    window encoders (transformer, LSTM), quiet-window filter, reconstruction-error measure
    tests/

`data/`, `runs/` and `logs/` are not tracked. Every run writes a provenance record (arguments, parameters, commit,
package versions, input hashes) and refuses to overwrite an earlier output.

## Running

The project uses uv. The deep stage needs the `deep` extra (PyTorch).

    uv sync
    uv run pytest

    uv run python -m gnss_forecasting.fetch_tenv3 --out data/gnss --log logs/fetch_tenv3.log
    uv run python -m gnss_forecasting.fetch_kenv --out data/gnss --log logs/fetch_kenv.log
    uv run python -m gnss_forecasting.fetch_catalog data/catalog/emsc_m3.csv --start 2004-01-01 --end 2026-11-28
    uv run python -m gnss_forecasting.labels --gnss data/gnss --events catalog/events_m5_usgs.csv --out data/labels
    uv run python -m gnss_forecasting.cube --gnss data/gnss --out data/cube/cube.npz
    uv run python -m gnss_forecasting.scatter --kenv data/gnss/kenv --cube data/cube/cube.npz \
        --out data/cube/scatter.npz --jobs 6
    uv run python -m gnss_forecasting.features --out data/features/features.npz
    uv run python -m gnss_forecasting.score --out runs/dev_loyo
    uv run python -m gnss_forecasting.score --shift-null 200 --out runs/dev_loyo

Each module's docstring gives its inputs, outputs and options. The scoring modules read the train years only,
except where a docstring says otherwise.

## License

MIT, see `LICENSE`.
