set -u
D=$(cd "$(dirname "$0")" && pwd)
cd ~/sim/RoboDojo
export PYTHONPATH=$HOME/sim/deps OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
mkdir -p "$D/native"
for task in plug_in_charger press_by_number cover_blocks align_blocks hang_mugs insert_tubes classify_objects classify_objects_by_language play_stacking_toy pack_objects_into_box; do
    timeout -k 8s 155s ~/pi05-isaac/.venv/bin/python "$D/native_validation.py" --task_name "$task" --out "$D/native" --policy hold --headless --enable_cameras > "$D/$task.log" 2>&1
    echo "$task $?" >> "$D/status"
    tail -c 1600 "$D/$task.log" > "$D/native/$task.txt"
    if [ "$(wc -l < "$D/status")" = 2 ] && ! ls "$D"/native/*.json >/dev/null 2>&1; then break; fi
done
cd "$D"
tar czf check.tar.gz native status
cat status
