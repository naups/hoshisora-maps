#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MC_DIR="${MC_SERVER_DIR:-/home/nnaup/Server/Game/Hoshisora_26.2}"
SERVER_JAR="$MC_DIR/versions/26.2/server-26.2.jar"
FABRIC_API_JAR="$MC_DIR/mods/fabric-api-0.161.0+26.2.jar"
POLYMER_JAR="$MC_DIR/mods/polymer-bundled-0.17.5+26.2.jar"

rm -rf build/classes build/hoshisora-maps-companion.jar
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
