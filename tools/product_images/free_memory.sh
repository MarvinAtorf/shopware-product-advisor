#!/bin/bash
# Free RAM before generating product images on a 16 GB Mac.
#
#   tools/product_images/free_memory.sh            # memory and swap now
#   tools/product_images/free_memory.sh --list     # apps --quit would close, with their RAM
#   tools/product_images/free_memory.sh --quit     # ask once, then quit them
#   tools/product_images/free_memory.sh --quit --yes
#
# Apps quit gracefully (AppleScript "quit"). One that is still running after
# 15 s is force-killed. Docker Desktop is on the list: all containers stop.
# The app that hosts this terminal is never quit, even if it is on the list.
# Add more apps with EXTRA_APPS="Spotify,Figma".

set -u

HEAVY_APPS=(
  "Docker" "Cursor" "Visual Studio Code" "PyCharm" "IntelliJ IDEA"
  "Google Chrome" "Safari" "Firefox" "Arc" "Brave Browser" "Microsoft Edge" "Comet"
  "Slack" "Discord" "WhatsApp" "Telegram" "Signal" "Microsoft Teams" "zoom.us"
  "Spotify" "Notion" "Figma" "Obsidian" "Microsoft Outlook" "Microsoft Word"
  "Microsoft Excel" "Microsoft PowerPoint" "Preview" "Photos" "Music" "Mail"
)
if [ -n "${EXTRA_APPS:-}" ]; then
  IFS=',' read -r -a extra <<<"$EXTRA_APPS"
  HEAVY_APPS+=("${extra[@]}")
fi
QUIT_TIMEOUT=15

print_stats() {
  local page free inactive spec compressed
  page=$(vm_stat | sed -n 's/.*page size of \([0-9]*\) bytes.*/\1/p')
  pages() { vm_stat | awk -v k="$1" -F: '$1==k {gsub(/[ .]/,"",$2); print $2}'; }
  free=$(pages "Pages free")
  inactive=$(pages "Pages inactive")
  spec=$(pages "Pages speculative")
  compressed=$(pages "Pages occupied by compressor")
  awk -v p="$page" -v f="$free" -v i="$inactive" -v s="$spec" -v c="$compressed" 'BEGIN {
    g = 1024 * 1024 * 1024
    printf "RAM: free %.1f GB, free+inactive %.1f GB, compressor %.1f GB\n", f*p/g, (f+i+s)*p/g, c*p/g
  }'
  echo "Swap: $(sysctl -n vm.swapusage)"
}

# App bundle that this shell runs inside (Terminal, iTerm2, Cursor, ...).
host_app() {
  local pid=$$ comm
  while [ "$pid" -gt 1 ]; do
    comm=$(ps -o comm= -p "$pid" 2>/dev/null) || break
    case "$comm" in
      *.app/Contents/*)
        basename "${comm%%.app/Contents/*}"
        return
        ;;
    esac
    pid=$(ps -o ppid= -p "$pid" | tr -d ' ')
  done
}

is_running() {
  pgrep -f "/$1.app/Contents/MacOS/" >/dev/null 2>&1
}

app_rss_mb() {
  local vm=""
  # Docker Desktop's Linux VM runs as an Apple Virtualization process outside Docker.app.
  [ "$1" = "Docker" ] && vm="com.apple.Virtualization.VirtualMachine"
  ps -axo rss=,comm= | awk -v app="/$1.app/" -v vm="$vm" '
    index($0, app) || (vm != "" && index($0, vm)) {kb += $1}
    END {printf "%d", kb/1024}'
}

candidates() {
  local host app
  host=$(host_app)
  for app in "${HEAVY_APPS[@]}"; do
    [ "$app" = "$host" ] && continue
    is_running "$app" && echo "$app"
  done
}

list_apps() {
  local host found=0 app
  host=$(host_app)
  if [ -n "$host" ]; then echo "Kept open (hosts this terminal): $host"; fi
  while IFS= read -r app; do
    [ -z "$app" ] && continue
    found=1
    printf "  %-24s %6s MB\n" "$app" "$(app_rss_mb "$app")"
  done < <(candidates)
  if [ "$found" = 0 ]; then echo "  No heavy apps from the list are running."; fi
}

quit_app() {
  local app=$1 waited=0
  echo "Quitting $app ..."
  osascript -e "quit app \"$app\"" >/dev/null 2>&1
  while is_running "$app" && [ "$waited" -lt "$QUIT_TIMEOUT" ]; do
    sleep 1
    waited=$((waited + 1))
  done
  if is_running "$app"; then
    echo "  $app did not quit within ${QUIT_TIMEOUT}s, force-killing."
    pkill -9 -f "/$app.app/Contents/" 2>/dev/null
    sleep 1
  fi
  is_running "$app" && echo "  $app is still running." || echo "  $app closed."
}

mode=stats
yes=0
for arg in "$@"; do
  case "$arg" in
    --list) mode=list ;;
    --quit) mode=quit ;;
    --yes) yes=1 ;;
    --stats) mode=stats ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "Unknown option $arg" >&2; exit 2 ;;
  esac
done

case "$mode" in
  stats)
    print_stats
    ;;
  list)
    print_stats
    echo "Apps --quit would close:"
    list_apps
    ;;
  quit)
    echo "Before:"
    print_stats
    echo "Apps to close:"
    list_apps
    apps=()
    while IFS= read -r app; do [ -n "$app" ] && apps+=("$app"); done < <(candidates)
    if [ "${#apps[@]}" -eq 0 ]; then
      exit 0
    fi
    if [ "$yes" != 1 ]; then
      read -r -p "Quit these apps? [y/N] " answer
      case "$answer" in y|Y|yes) ;; *) echo "Nothing closed."; exit 0 ;; esac
    fi
    for app in "${apps[@]}"; do quit_app "$app"; done
    sleep 3
    echo "After:"
    print_stats
    ;;
esac
