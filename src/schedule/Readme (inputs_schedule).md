## Inputs expected by `schedule.py`

The script plans **one day**. All times are local time, 24-hour clock. Power is in **kW**, energy in **kWh**.

### 1. `system` : Python `dict` (loaded with `json.load` from `system.json`)

All values are JSON **numbers** (not strings). Required keys:

- `battery_capacity_kwh` : `float`. Battery capacity, in kWh.
- `battery_reserve_kwh` : `float`. Minimum level the battery must never go below, in kWh (0.30).
- `battery_max_discharge_kw` : `float`. Maximum battery discharge power, in kW.
- `inverter_max_kw` : `float`. Maximum total power the inverter can deliver, in kW.
- `genset_derated_kw` : `float`. Generator power **at the shelter's altitude**, in kW (12.0 at 2,500 m, not the 20 kW nominal).
- `genset_max_kwh_per_day` : `float`. Maximum energy the generator may produce over the day (fuel budget), in kWh.
- `end_of_day_soc_target_kwh` : `float`. Battery level wanted at the end of the day, in kWh.
- `initial_soc_kwh` : `dict[str, float]`. Battery level at 00:00 in kWh, **one entry per scenario name**, for example `{"today": 14.2}`. The key must match the scenario name given to `run` (see section 5).

Informative keys, not used in the calculations: `pv_peak_kwc` (`float`), `genset_nominal_kw` (`float`), `genset_altitude_m` (`int`).

Warning: the script converts every key ending in `_kw` or `_kwh` to integers, so a key with that ending must hold a number (or a `dict`), never a string or a list.

### 2. `forecast` : pandas `DataFrame` (from `forecast_<scenario>.csv`)

- Exactly **24 rows**, **sorted by `hour` from 0 to 23** (the script reads rows by position, it does not sort).
- No missing values and no duplicated hour.

Columns:

- `hour` : `int`, from 0 to 23. Row `h` covers `h:00` to `h+1:00`.
- `cloud_cover_pct` : `int` or `float`, from 0 to 100. Only copied into the output table, but the column **must exist**.
- `pv_kw` : `float`, ≥ 0. Predicted **average** photovoltaic power during the hour, in kW.
- `base_load_kw` : `float`, ≥ 0. Predicted **average** consumption of the essential loads during the hour, in kW. It must **not include the tasks listed in `tasks.csv`**, otherwise their consumption is counted twice.

An average power of X kW over one hour is the same as X kWh for that hour.

### 3. `tasks` : pandas `DataFrame` (from `tasks.csv`)

One row per task. Columns:

- `task_id` : `str`, unique. Used as a dictionary key.
- `name` : `str`.
- `priority` : `int` from 1 to 5 (5 = essential). Weight of the task in the objective.
- `duration_min` : `int`, > 0. Exact duration in minutes. A task cannot be interrupted.
- `power_kw` : `float`, > 0. Power drawn during the whole duration, in kW. Use a representative **average** power: the energy of the task is `power_kw × duration_min / 60`.
- `earliest_start` : `str` in the format `"HH:MM"`. Earliest start time.
- `deadline` : `str` in the format `"HH:MM"`. Latest **end** time (not the latest start). If `deadline − earliest_start` is shorter than `duration_min`, the task is excluded and listed as unscheduled.
- `forced_start` : `str` in the format `"HH:MM"`, or **empty**. If filled, the task has already been done at that time and its start is imposed. The column **must exist** even if all cells are empty.

Times must be between `"00:00"` and `"23:59"` and zero-padded (`"08:30"`, not `"8:30"`). A task cannot run past midnight, and `"24:00"` is not accepted.

### 4. What the script returns

- `solve(system, forecast, tasks, soc0, time_limit=20)` returns `(plan, gen, status)`:
  - `plan` : `dict[str, int]`, `{task_id: start minute counted from midnight}`, scheduled tasks only.
  - `gen` : `list[int]` of 24 values, the average generator power for each hour, in **watts**.
  - `status` : `str` (`"OPTIMAL"`, `"FEASIBLE"`, or another value). If no schedule exists, the result is `(None, None, status)`.
- `build_agenda(tasks, plan)` returns a `DataFrame` with the columns `task_id`, `name`, `priority`, `status` (`"planifiée"` or `"NON planifiée"`), `start` and `end` (`"HH:MM"` as `str`, `NaN` if unscheduled), `power_kw`, `energy_kwh`, `forced` (`bool`).
- `check(...)` returns `(hourly, problems)`: `hourly` is a `DataFrame` with `hour`, `pv_kw`, `base_kw`, `genset_kw`, `tasks_kwh`, `soc_kwh`, `cloud_cover_pct`; `problems` is a `list[str]` (empty if everything is valid).
- `greedy(system, forecast, tasks, soc0)` returns `(plan, gen)`, with the same types as `solve`.

### 5. Entry point

`run(scenario: str, **options)` reads `system.json`, `forecast_<scenario>.csv` and `tasks.csv` from the `data/sample/` folder. For a real day, use any scenario name (for example `"today"`), provide `forecast_today.csv` and put `{"today": <battery level>}` in `initial_soc_kwh`.


### Open questions to discuss 

- [ ] **Double counting:** does `base_load_kw` in the forecast exclude the consumption of the tasks listed in `tasks.csv`? If it comes from the monitoring history, it already contains past tasks and they would be counted twice.
- [ ] **Usable battery capacity:** the project table gives 61.44 kWh nominal (12 batteries). What is the usable capacity (allowed depth of discharge)? The same question applies to the real inverter power limit.
- [ ] **Task durations and power:** how long does each task really last, and what is its power profile? For example, the dishwasher is listed at 5,450 W peak but only 227 Wh per cycle, so its average power over a cycle is much lower. The keeper should confirm these values.
- [ ] **Initial battery level:** where does `initial_soc_kwh` come from for a real day (last measurement of the monitoring data)? Who provides it?
- [ ] **Configuration:** should the electrical system limits come from `config.example.json` / `config.py` or from `data/sample/system.json`?
- [ ] **Generator fuel budget and end-of-day target:** what are the real values of `genset_max_kwh_per_day` and `end_of_day_soc_target_kwh`? Both are placeholders for now.
- [ ] **Priorities:** are some tasks mandatory (they must always be scheduled)? Should priorities count linearly, as they do today?
- [ ] **Hourly electricity chart:** the build steps ask for it. Does it belong to the forecast side or to the agenda side?
- [ ] **File location:** should the agenda code live in `src/schedule.py` or in a `src/schedule/` folder?