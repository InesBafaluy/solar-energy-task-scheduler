# run_website.py
# Website of the energy agenda of the Refugi de l'Illa.
#   - it shows the agendas written by the scheduler    (outputs/agenda_<day>.csv and outputs/hourly_<day>.csv)
#   - the keepers can change the list of their tasks  (data/sample/tasks.csv, the file read by schedule.py)
#   - the keepers can plan a day with one button       (the site runs main.py for that day)
#     or recompute a test day without internet         (the site runs schedule.run('sunny') or 'cloudy')
#   - every evening the site plans the next day itself (so the agenda of tomorrow is always ready)
#
# Install Flask once :  pip install flask
# Run the site : open this file in VS Code and click "Run Python File" (or : python website/run_website.py).
# Keep the terminal open while the site is used. To stop the site : click in the terminal and press Ctrl+C.

import os
import re
import sys
import glob
import time
import socket
import logging
import threading
import subprocess
import webbrowser
from datetime import datetime, timedelta

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory, redirect

WEBSITE_DIR = os.path.dirname(os.path.abspath(__file__))   # .../solar-energy-task-scheduler/website
PROJECT_DIR = os.path.dirname(WEBSITE_DIR)                  # .../solar-energy-task-scheduler
os.chdir(PROJECT_DIR)                # main.py and config.py use paths that start from the project folder
sys.path.append(PROJECT_DIR)         # so that Python finds config.py
import config

# ------------------------------------------------------------------------------------------------
# Settings of the site
# ------------------------------------------------------------------------------------------------
TASKS_PATH = os.path.join('data', 'sample', 'tasks.csv')            # the file read by schedule.load_data()
TASKS_BACKUP_PATH = os.path.join('data', 'sample', 'tasks_backup.csv')
TASK_COLUMNS = ['task_id', 'name', 'priority', 'duration_min', 'power_kw',
                'earliest_start', 'deadline', 'forced_start']        # the columns used by schedule.py
TEST_DAYS = ['sunny', 'cloudy']   # the test days of schedule.py (forecast in data/sample/forecast_<day>.csv)
AUTO_PLAN_HOUR = 18          # every day from 18:00, the site plans the next day by itself
PLAN_TIMEOUT_S = 15 * 60     # main.py is stopped if it takes more than 15 minutes
FIRST_PORT = 8000            # the site uses the first free port from 8000

app = Flask(__name__)
logging.getLogger('werkzeug').setLevel(logging.ERROR)   # do not print a line in the terminal for every request

# State of the planning : main.py runs in the background and the page asks every 2 seconds how it is going
planning = {'running': False, 'day': None, 'ok': None, 'log': '', 'started': None, 'finished': None}
planning_lock = threading.Lock()     # two requests at the same time cannot start two plannings


# ------------------------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------------------------
def is_time(text):
    """True for a time written HH:MM, from 00:00 to 24:00."""
    if not re.fullmatch(r'\d{2}:\d{2}', text):
        return False
    hours, minutes = int(text[:2]), int(text[3:])
    return (hours < 24 and minutes < 60) or text == '24:00'


def to_minutes(text):
    """'09:30' -> 570 minutes after midnight (same idea as to_min in schedule.py)."""
    return int(text[:2]) * 60 + int(text[3:])


def is_date(text):
    """True for a date written YYYY-MM-DD, the format that main.py expects."""
    try:
        datetime.strptime(text, '%Y-%m-%d')
        return True
    except ValueError:
        return False


def is_test_day(text):
    """True for a test day of schedule.py whose forecast file exists (no internet needed to plan it)."""
    return text in TEST_DAYS and os.path.exists(os.path.join('data', 'sample', 'forecast_' + text + '.csv'))


def agenda_paths(day):
    return (os.path.join(config.OUTPUT_DIR, 'agenda_' + day + '.csv'),
            os.path.join(config.OUTPUT_DIR, 'hourly_' + day + '.csv'))


def list_days():
    """Every day for which the scheduler wrote both outputs/agenda_<day>.csv and outputs/hourly_<day>.csv."""
    days = []
    for path in glob.glob(os.path.join(config.OUTPUT_DIR, 'agenda_*.csv')):
        day = os.path.basename(path)[len('agenda_'):-len('.csv')]
        agenda_path, hourly_path = agenda_paths(day)
        if os.path.exists(hourly_path):
            computed = max(os.path.getmtime(agenda_path), os.path.getmtime(hourly_path))   # seconds since 1970
            days.append({'id': day, 'is_date': is_date(day), 'computed_epoch': computed})
    days.sort(key=lambda d: (not d['is_date'], d['id']))   # real days first, in date order, then the test days
    return days


# ------------------------------------------------------------------------------------------------
# Planning : run main.py for one day, in the background
# ------------------------------------------------------------------------------------------------
def run_main(day, battery_kwh):
    if is_date(day):                                               # a real day : weather, prediction, scheduler
        command = [sys.executable, 'main.py', day]                 # sys.executable = the Python running this site
        if battery_kwh is not None:
            command.append(str(battery_kwh))                       # optional 2nd argument of main.py
    else:                                                          # a test day : only the scheduler of schedule.py
        command = [sys.executable, '-c', 'from src.schedule import schedule; schedule.run("' + day + '")']
    environment = dict(os.environ, PYTHONIOENCODING='utf-8')       # the accents in the messages of schedule.py
    try:
        result = subprocess.run(command, cwd=PROJECT_DIR, capture_output=True, text=True, encoding='utf-8',
                                errors='replace', timeout=PLAN_TIMEOUT_S, env=environment)
        log = result.stdout + result.stderr
        ok = result.returncode == 0 and os.path.exists(agenda_paths(day)[0])
    except subprocess.TimeoutExpired:
        log, ok = 'main.py took more than ' + str(PLAN_TIMEOUT_S // 60) + ' minutes and was stopped.', False
    except OSError as error:
        log, ok = 'Could not start the planning : ' + str(error), False
    with planning_lock:
        planning.update(running=False, ok=ok, log=log[-5000:], finished=datetime.now().strftime('%H:%M:%S'))
    print(datetime.now().strftime('%H:%M'), 'planning of', day, ':', 'done' if ok else 'FAILED (the site shows why)')


def start_planning(day, battery_kwh=None):
    """Start main.py in the background. Returns False if a planning is already running."""
    with planning_lock:
        if planning['running']:
            return False
        planning.update(running=True, day=day, ok=None, log='', started=datetime.now().strftime('%H:%M:%S'),
                        finished=None)
    print(datetime.now().strftime('%H:%M'), 'planning of', day, 'started')
    threading.Thread(target=run_main, args=(day, battery_kwh), daemon=True).start()
    return True


def auto_planner():
    """Every minute : from AUTO_PLAN_HOUR, plan tomorrow if its agenda is missing or was computed before today."""
    tried_on = None                                   # the day when the automatic planning was last tried
    while True:
        now = datetime.now()
        tomorrow = (now + timedelta(days=1)).date().isoformat()
        agenda_path = agenda_paths(tomorrow)[0]
        up_to_date = os.path.exists(agenda_path) and \
            datetime.fromtimestamp(os.path.getmtime(agenda_path)).date() == now.date()
        if now.hour >= AUTO_PLAN_HOUR and not up_to_date and tried_on != now.date():
            tried_on = now.date()                     # only one try per evening, even if it fails
            start_planning(tomorrow)
        time.sleep(60)


# ------------------------------------------------------------------------------------------------
# Safety : the site answers only to this computer
# ------------------------------------------------------------------------------------------------
@app.before_request
def only_this_computer():
    if request.host.split(':')[0] not in ('localhost', '127.0.0.1'):
        return 'This site only answers on localhost.', 403
    if request.method == 'POST' and not request.is_json:          # the page always sends JSON
        return jsonify({'ok': False, 'error': 'The data must be sent as JSON.'}), 415


# ------------------------------------------------------------------------------------------------
# Pages and data files
# ------------------------------------------------------------------------------------------------
@app.route('/')
def home():
    return redirect('/website/')


@app.route('/website/')
def page():
    return send_from_directory(WEBSITE_DIR, 'index.html')


@app.route('/outputs/<path:file_name>')
def output_file(file_name):
    response = send_from_directory(os.path.join(PROJECT_DIR, config.OUTPUT_DIR), file_name)
    response.headers['Cache-Control'] = 'no-store'                # always the latest version of the file
    return response


# ------------------------------------------------------------------------------------------------
# API used by the page (it answers in JSON)
# ------------------------------------------------------------------------------------------------
@app.route('/api/config')
def api_config():
    return jsonify({'shelterName': config.SHELTER_NAME, 'outputsFolder': '/outputs/', 'autoPlanHour': AUTO_PLAN_HOUR,
                    'testDays': [day for day in TEST_DAYS if is_test_day(day)]})


@app.route('/api/days')
def api_days():
    tasks_changed = os.path.getmtime(TASKS_PATH) if os.path.exists(TASKS_PATH) else None
    return jsonify({'days': list_days(), 'tasks_changed': tasks_changed})


@app.route('/api/tasks', methods=['GET'])
def api_get_tasks():
    if not os.path.exists(TASKS_PATH):
        return jsonify({'tasks': [], 'warning': TASKS_PATH + ' does not exist yet: add the tasks and save.'})
    tasks = pd.read_csv(TASKS_PATH, dtype=str).fillna('')         # everything as text, empty cells = ''
    return jsonify({'tasks': tasks.to_dict(orient='records')})


def check_task(row):
    """Checks one task sent by the page. Returns (clean task, list of problems)."""
    problems = []
    name = str(row.get('name', '')).strip()
    if name == '' or len(name) > 80:
        problems.append('the name must have 1 to 80 characters')
    try:
        priority = int(row.get('priority'))
        if not 1 <= priority <= 5:
            raise ValueError
    except (TypeError, ValueError):
        priority = None
        problems.append('the priority must be 1 to 5')
    try:
        duration = int(row.get('duration_min'))
        if not 0 < duration <= 24 * 60:
            raise ValueError
    except (TypeError, ValueError):
        duration = None
        problems.append('the duration must be a whole number of minutes')
    try:
        power = float(row.get('power_kw'))
        if not 0 <= power <= config.INVERTER_AC_LIMIT_KW * config.NUMBER_OF_INVERTERS:
            raise ValueError
    except (TypeError, ValueError):
        power = None
        problems.append('the power must be a number of kW, at most the inverter limit')
    earliest = str(row.get('earliest_start', '')).strip()
    deadline = str(row.get('deadline', '')).strip()
    fixed = str(row.get('forced_start', '')).strip()
    if not is_time(earliest) or not is_time(deadline):
        problems.append('"allowed from" and "must end by" must be times HH:MM')
    elif not fixed and duration and to_minutes(deadline) - to_minutes(earliest) < duration:
        problems.append('the time window is shorter than the duration, the task could never be planned')
    if fixed and not is_time(fixed):
        problems.append('the fixed start must be a time HH:MM, or empty')
    elif fixed and duration and to_minutes(fixed) + duration > 24 * 60:
        problems.append('with this fixed start the task ends after midnight')
    clean = {'task_id': str(row.get('task_id', '')).strip(), 'name': name, 'priority': priority,
             'duration_min': duration, 'power_kw': power, 'earliest_start': earliest, 'deadline': deadline,
             'forced_start': fixed}
    return clean, problems


@app.route('/api/tasks', methods=['POST'])
def api_save_tasks():
    rows = request.get_json().get('tasks', [])
    if not rows:
        return jsonify({'ok': False, 'errors': ['The list is empty: keep at least one task.']}), 400
    if planning['running']:
        return jsonify({'ok': False, 'errors': ['A day is being planned: save again when it is finished.']}), 409

    tasks, errors = [], []
    for number, row in enumerate(rows, start=1):
        task, problems = check_task(row)
        if problems:
            errors.append('Line ' + str(number) + ' (' + (task['name'] or 'no name') + ') : ' + ', '.join(problems))
        tasks.append(task)
    if errors:
        return jsonify({'ok': False, 'errors': errors}), 400

    # A new task has no identifier yet : it gets the next free one (T11, T12...)
    used = {t['task_id'] for t in tasks if t['task_id']}
    seen = set()
    for task in tasks:
        if task['task_id'] == '' or task['task_id'] in seen:       # new task, or the same identifier twice
            number = 1
            while 'T' + str(number).zfill(2) in used:
                number += 1
            task['task_id'] = 'T' + str(number).zfill(2)
            used.add(task['task_id'])
        seen.add(task['task_id'])

    new_tasks = pd.DataFrame(tasks, columns=TASK_COLUMNS)
    if os.path.exists(TASKS_PATH):
        old_tasks = pd.read_csv(TASKS_PATH, dtype=str)
        old_tasks.to_csv(TASKS_BACKUP_PATH, index=False)          # copy of the previous list, just in case
        extra = [c for c in old_tasks.columns if c not in TASK_COLUMNS]
        if extra:                                                  # keep the other columns of the file, if any
            old_extra = old_tasks[['task_id'] + extra].drop_duplicates(subset='task_id')
            new_tasks = new_tasks.merge(old_extra, on='task_id', how='left')
    new_tasks.to_csv(TASKS_PATH, index=False)
    print(datetime.now().strftime('%H:%M'), 'task list saved :', len(new_tasks), 'tasks')
    return jsonify({'ok': True, 'count': len(new_tasks)})


@app.route('/api/plan', methods=['GET'])
def api_plan_status():
    with planning_lock:
        return jsonify(planning)


@app.route('/api/plan', methods=['POST'])
def api_plan():
    body = request.get_json()
    day = str(body.get('day', ''))
    if not is_date(day) and not is_test_day(day):
        return jsonify({'ok': False, 'error': 'Choose a day (YYYY-MM-DD) or a test day.'}), 400
    battery = body.get('battery_kwh')
    if battery in ('', None):
        battery = None                                             # main.py then uses its own default
    else:
        try:
            battery = float(battery)
            if not 0 <= battery <= config.BATTERY_CAPACITY_KWH:
                raise ValueError
        except (TypeError, ValueError):
            return jsonify({'ok': False, 'error': 'The battery level must be between 0 and '
                            + str(config.BATTERY_CAPACITY_KWH) + ' kWh, or empty.'}), 400
    if not start_planning(day, battery):
        return jsonify({'ok': False, 'error': 'A day is already being planned: wait until it is finished.'}), 409
    return jsonify({'ok': True})


# ------------------------------------------------------------------------------------------------
# Start
# ------------------------------------------------------------------------------------------------
def free_port(first):
    for port in range(first, first + 20):
        with socket.socket() as test:
            if test.connect_ex(('127.0.0.1', port)) != 0:            # nobody answers on this port : it is free
                return port
    sys.exit('No free port between ' + str(first) + ' and ' + str(first + 19) + '.')


if __name__ == '__main__':
    if not os.path.exists('main.py'):
        print('WARNING : main.py was not found in', PROJECT_DIR, ': planning a day will not work.')
    if not os.path.exists(TASKS_PATH):
        print('WARNING :', TASKS_PATH, 'was not found : pull the project, or create the tasks on the site.')
    print('Agendas found :', [d['id'] for d in list_days()] or 'none yet')

    threading.Thread(target=auto_planner, daemon=True).start()
    port = free_port(FIRST_PORT)
    url = 'http://localhost:' + str(port) + '/website/'
    print('The site is running at', url)
    print('Keep this terminal open. To stop the site : click in the terminal and press Ctrl+C.')
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()      # open the browser once the server is ready
    app.run(host='127.0.0.1', port=port, debug=False, use_reloader=False, threaded=True)
