# This script runs the feature engineering process

echo "Starting Insider Trading Feature Engineering..."

# Directory stuff
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOGS_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOGS_DIR"

#log file
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="$LOGS_DIR/feature_engineering_$TIMESTAMP.log"

echo "Log file: $LOG_FILE"
echo "Starting background process..."

# Run the py script in the bg 
cd "$SCRIPT_DIR"
nohup python -u generate_insider_features.py > "$LOG_FILE" 2>&1 &

PID=$!

echo "Started in background with PID: $PID"
echo "to view logs tail -f $LOG_FILE"
echo "Check if process is running: ps -p $PID"
echo ""
echo "To stop the process: kill $PID"
echo ""

echo "$PID" > "$LOGS_DIR/feature_engineering.pid"
echo "PID saved to: $LOGS_DIR/feature_engineering.pid"

# initial output
echo "Initial output:"
sleep 2
head -20 "$LOG_FILE" 2>/dev/null || echo "Log file not yet created..."

echo ""
echo "Feature engineering is running in the background."
echo "Use 'tail -f $LOG_FILE' to monitor progress."



# chmod +x /Users/fuadhassan/Desktop/insider_feed/scripts/run_feature_engineering.sh