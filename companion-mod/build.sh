#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MC_DIR="${MC_SERVER_DIR:-/home/nnaup/Server/Game/MinecraftBaru}"
if [ -n "${MC_VERSION:-}" ]; then
  SERVER_JAR="$MC_DIR/versions/${MC_VERSION}/server-${MC_VERSION}.jar"
else
  SERVER_JAR="$(find "$MC_DIR/versions" -maxdepth 2 -type f -name 'server-*.jar' | sort -V | tail -n 1)"
fi
FABRIC_API_JAR="$(find "$MC_DIR/mods" -maxdepth 1 -type f -name 'fabric-api-*.jar' | sort -V | tail -n 1)"
POLYMER_JAR="$(find "$MC_DIR/mods" -maxdepth 1 -type f -name 'polymer-bundled-*.jar' | sort -V | tail -n 1)"

for req in SERVER_JAR FABRIC_API_JAR POLYMER_JAR; do
  if [ -z "${!req}" ] || [ ! -f "${!req}" ]; then
    echo "ERROR: ${req} not found under ${MC_DIR}" >&2
    exit 1
  fi
done

echo "Building against: $(basename "$SERVER_JAR"), $(basename "$FABRIC_API_JAR"), $(basename "$POLYMER_JAR")"

rm -rf build/deps build/classes build/hoshisora-maps-companion.jar
mkdir -p build/deps build/classes

unzip -q -j -o "$FABRIC_API_JAR" 'META-INF/jars/*.jar' -d build/deps/
unzip -q -j -o "$POLYMER_JAR" 'META-INF/jars/*.jar' -d build/deps/

LIB_CP="$(find "$MC_DIR/libraries" -name '*.jar' -print0 | tr '\0' ':')"
DEPS_CP="$(find build/deps -name '*.jar' -print0 | tr '\0' ':')"
COMPILE_CP="${SERVER_JAR}:${LIB_CP}${DEPS_CP}"

mapfile -t JAVA_SOURCES < <(find src/main/java -name '*.java' | sort)
javac --release 25 -Xlint:unchecked,deprecation -Werror \
  -cp "$COMPILE_CP" \
  -d build/classes \
  "${JAVA_SOURCES[@]}"

cp -r src/main/resources/. build/classes/

jar --create --file build/hoshisora-maps-companion.jar -C build/classes .

JAR_SIZE="$(wc -c < build/hoshisora-maps-companion.jar)"
echo "Built build/hoshisora-maps-companion.jar (${JAR_SIZE} bytes)"
if [ "$JAR_SIZE" -ge 51200 ]; then
  echo "ERROR: JAR size ${JAR_SIZE} exceeds 50 KB limit" >&2
  exit 1
fi
