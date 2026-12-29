#!/bin/bash

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
STOP_FILE="/tmp/av_pipeline_stop"
DASHBOARD_PID=""

WT="/mnt/c/Users/vvhss/AppData/Local/Microsoft/WindowsApps/wt.exe"

# ==================================================
# WORKER MODE
# ==================================================

if [ "$1" = "worker" ]; then
    MODULE="$2"

    source /opt/ros/jazzy/setup.bash
    source "$PROJECT_ROOT/.venv/bin/activate"

    case "$MODULE" in
        fusion)
            python3 "$PROJECT_ROOT/sensor_data_generation/sensor_fusion.py" &
            CHILD_PID=$!
            ;;
        sensors)
            "$PROJECT_ROOT/sensor_data_generation/run_all_sensors.sh" &
            CHILD_PID=$!
            ;;
        perception)
            python3 "$PROJECT_ROOT/perception/perception.py" &
            CHILD_PID=$!
            ;;
        uncertainty)
            python3 "$PROJECT_ROOT/perception/uncertainty.py" &
            CHILD_PID=$!
            ;;
        planner)
            python3 "$PROJECT_ROOT/decision_making/planner.py" &
            CHILD_PID=$!
            ;;
        safety_supervisor)
            python3 "$PROJECT_ROOT/decision_making/safety_supervisor.py" &
            CHILD_PID=$!
            ;;
        vehicle_execution)
            python3 "$PROJECT_ROOT/vehicle_execution/motion_execution.py" &
            CHILD_PID=$!
            ;;
        corrector)
            python3 "$PROJECT_ROOT/closed_loop control/AI_corrector.py" &
            CHILD_PID=$!
            ;;
        *)
            echo "Unknown worker module: $MODULE"
            exit 1
            ;;
    esac

    while kill -0 "$CHILD_PID" 2>/dev/null; do
        if [ -f "$STOP_FILE" ]; then
            kill "$CHILD_PID" 2>/dev/null || true
            wait "$CHILD_PID" 2>/dev/null || true
            exit 0
        fi
        sleep 0.2
    done

    wait "$CHILD_PID" 2>/dev/null || true
    exit 0
fi

# ==================================================
# MASTER MODE
# ==================================================

rm -f "$STOP_FILE"

cleanup() {
    # Ignore additional Ctrl+C while shutting down.
    trap '' INT TERM
    trap - EXIT

    echo
    echo "================================================"
    echo "       STOPPING COMPLETE AV PIPELINE"
    echo "================================================"

    # Signal workers first, so every worker can see the shutdown file.
    touch "$STOP_FILE"
    echo "Shutdown signal sent to worker windows."

    # Stop the dashboard process if it was started.
    if [ -n "$DASHBOARD_PID" ] && kill -0 "$DASHBOARD_PID" 2>/dev/null; then
        kill -TERM "$DASHBOARD_PID" 2>/dev/null || true
        wait "$DASHBOARD_PID" 2>/dev/null || true
    fi

    # Allow workers time to notice the signal and exit.
    sleep 3
    rm -f "$STOP_FILE"

    echo "Shutdown signal cleared."
    echo "================================================"
    exit 0
}

# Use a dedicated INT handler rather than relying on EXIT or read behavior.
trap cleanup INT TERM

# ==================================================
# OPEN EIGHT PIPELINE WINDOWS
# ==================================================

"$WT" --window new --title "01 | SENSOR FUSION" \
    wsl.exe bash "$PROJECT_ROOT/run_full_pipeline.sh" worker fusion &

"$WT" --window new --title "02 | ALL SENSORS" \
    wsl.exe bash "$PROJECT_ROOT/run_full_pipeline.sh" worker sensors &

"$WT" --window new --title "03 | PERCEPTION" \
    wsl.exe bash "$PROJECT_ROOT/run_full_pipeline.sh" worker perception &

"$WT" --window new --title "04 | UNCERTAINTY" \
    wsl.exe bash "$PROJECT_ROOT/run_full_pipeline.sh" worker uncertainty &

"$WT" --window new --title "05 | MOTION PLANNER" \
    wsl.exe bash "$PROJECT_ROOT/run_full_pipeline.sh" worker planner &

"$WT" --window new --title "06 | SAFETY SUPERVISOR" \
    wsl.exe bash "$PROJECT_ROOT/run_full_pipeline.sh" worker safety_supervisor &

"$WT" --window new --title "07 | VEHICLE EXECUTION" \
    wsl.exe bash "$PROJECT_ROOT/run_full_pipeline.sh" worker vehicle_execution &

"$WT" --window new --title "08 | AI CORRECTOR" \
    wsl.exe bash "$PROJECT_ROOT/run_full_pipeline.sh" worker corrector &

# ==================================================
# MASTER CONTROLLER
# ==================================================

printf '\n'
printf '%s\n' "================================================"
printf '%s\n' "       CLOSED-LOOP AV PIPELINE"
printf '%s\n' "================================================"
printf '%s\n' "  [01] SENSOR FUSION"
printf '%s\n' "  [02] ALL SENSORS"
printf '%s\n' "  [03] PERCEPTION"
printf '%s\n' "  [04] UNCERTAINTY"
printf '%s\n' "  [05] MOTION PLANNER"
printf '%s\n' "  [06] SAFETY SUPERVISOR"
printf '%s\n' "  [07] VEHICLE EXECUTION"
printf '%s\n' "  [08] AI CORRECTOR"
printf '%s\n' "================================================"
printf '%s\n' "  Type open and press Enter to launch the dashboard."
printf '%s\n' "  Press Ctrl+C in this terminal to stop the pipeline."
printf '%s\n' "================================================"
printf '\n'

while true; do
    IFS= read -r -p "Master command: " COMMAND
    READ_STATUS=$?

    if [ "$READ_STATUS" -ne 0 ]; then
        # If stdin closes, don't spin; request a clean shutdown.
        cleanup
    fi

    case "$COMMAND" in
        open)
            if [ -n "$DASHBOARD_PID" ] && kill -0 "$DASHBOARD_PID" 2>/dev/null; then
                echo "Dashboard is already running."
            elif [ ! -f "$PROJECT_ROOT/live_pipeline_dashboard.py" ]; then
                echo "Dashboard file not found:"
                echo "$PROJECT_ROOT/live_pipeline_dashboard.py"
                echo "Save it with this exact filename."
            else
                echo "Launching dashboard..."
                (
                    source /opt/ros/jazzy/setup.bash
                    source "$PROJECT_ROOT/.venv/bin/activate"
                    exec python3 "$PROJECT_ROOT/live_pipeline_dashboard.py"
                ) &
                DASHBOARD_PID=$!
                echo "Dashboard launched."
            fi
            ;;
        "")
            ;;
        *)
            echo "Unknown command. Type open to launch the dashboard."
            ;;
    esac
done
