# run_website.py
# Starts the energy agenda website on this computer and opens it in the web browser.
#
# In VS Code : open this file and click "Run Python File" (the triangle at the top right).
# Keep the terminal open while you use the site. To stop it : click in the terminal and press Ctrl+C.
#
# What it does :
#   1. it checks which agendas the scheduler has written in the outputs folder
#   2. it writes website/site_config.js with the values of config.py (shelter name, outputs folder, days)
#   3. it starts a small web server, only for this computer, and opens the site

import os
import sys
import glob
import json
import webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

WEBSITE_DIR = os.path.dirname(os.path.abspath(__file__))   # .../solar-energy-task-scheduler/website
PROJECT_DIR = os.path.dirname(WEBSITE_DIR)                  # .../solar-energy-task-scheduler
os.chdir(PROJECT_DIR)               # the server gives the files of the project folder, wherever the script is run from
sys.path.append(PROJECT_DIR)        # so that Python finds config.py
import config


## 1. Which days has the scheduler written ? (outputs/agenda_<day>.csv + outputs/hourly_<day>.csv)
days = []
for agenda_path in sorted(glob.glob(os.path.join(config.OUTPUT_DIR, 'agenda_*.csv'))):
    day = os.path.basename(agenda_path)[len('agenda_'):-len('.csv')]          # 'agenda_sunny.csv' -> 'sunny'
    hourly_path = os.path.join(config.OUTPUT_DIR, 'hourly_' + day + '.csv')
    if os.path.exists(hourly_path):
        days.append({'id': day, 'label': day.replace('_', ' ').capitalize()})
        print("Agenda found :", day)
    else:
        print("WARNING :", hourly_path, "is missing, so the day", day, "is not shown. Run the scheduler again.")

if len(days) == 0:
    print("No agenda found in", config.OUTPUT_DIR, ": run the scheduler first.",
          "It must write agenda_<day>.csv and hourly_<day>.csv in", config.OUTPUT_DIR)
    sys.exit()


## 2. Settings of the site, taken from config.py (same values everywhere in the project)
site_config = {'shelterName': config.SHELTER_NAME,
               'dataFolder': '../' + config.OUTPUT_DIR.strip('/') + '/',   # seen from website/
               'days': days}
with open(os.path.join(WEBSITE_DIR, 'site_config.js'), 'w', encoding='utf-8') as f:
    f.write('// Written by run_website.py from config.py, do not edit by hand.\n')
    f.write('const SITE_CONFIG = ' + json.dumps(site_config, ensure_ascii=False, indent=2) + ';\n')


## 3. Start the web server, only for this computer (127.0.0.1), on the first free port
class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass                        # do not print a line in the terminal for every file the browser asks


server = None
for port in range(8000, 8011):
    try:
        server = ThreadingHTTPServer(('127.0.0.1', port), QuietHandler)
        break
    except OSError:
        print("Port", port, "is already used, trying the next one")
if server is None:
    sys.exit("No free port between 8000 and 8010 : close the other site windows/terminals and try again.")

url = 'http://localhost:' + str(port) + '/website/'
print("The site is running at", url)
print("Keep this terminal open. To stop the site : click in the terminal and press Ctrl+C.")
webbrowser.open(url)
try:
    server.serve_forever()
except KeyboardInterrupt:
    print("Site stopped.")
