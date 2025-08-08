import os
print("Creating project structure for Insider Trading Activity Feed...")
folders = [
    "insider_feed/data",
    "insider_feed/scripts",
    "insider_feed/notebooks",
    "insider_feed/dashboard",
    "insider_feed/models",
    "insider_feed/utils"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

starter_files = {
    "insider_feed/README.md": "# Insider Trading Activity Feed\n\nProject to track and analyze daily insider trading activity.",
    "insider_feed/requirements.txt": "pandas\nrequests\nstreamlit\nschedule\nyfinance",
    "insider_feed/scripts/fetch_data.py": "# Script to fetch insider trading data from Finnhub or OpenInsider",
    "insider_feed/scripts/process_data.py": "# Script to process and aggregate insider trading data",
    "insider_feed/scripts/generate_feed.py": "# Script to create the ranked insider trading feed",
    "insider_feed/dashboard/app.py": "# Streamlit app to visualize the insider trading activity feed",
    "insider_feed/utils/helpers.py": "# Utility functions (e.g., role weighting, formatting)",
    "insider_feed/.gitignore": "__pycache__/\n.env\n*.pyc\n.DS_Store"
}

for path, content in starter_files.items():
    with open(path, "w") as f:
        f.write(content)

print("Project structure created successfully.")
print("Folders and starter files have been set up.")