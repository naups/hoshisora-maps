#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MC_DIR="${MC_SERVER_DIR:-/home/nnaup/Server/Game/Hoshisora_26.2}"
SERVER_JAR="$MC_DIR/versions/26.2/server-26.2.jar"
LIB_CP="$(find "$MC_DIR/libraries" -name '*.jar' -print0 | tr '\0' ':')"
DEPS_CP="$(find build/deps -name '*.jar' -print0 | tr '\0' ':')"
TEST_CP="build/classes:${SERVER_JAR}:${LIB_CP}${DEPS_CP}"

rm -rf build/test-classes
mkdir -p build/test-classes

javac --release 25 -Xlint:unchecked,deprecation -Werror \
  -cp "$TEST_CP" \
  -d build/test-classes \
  src/test/java/id/hoshisora/maps/CompanionTests.java

java -ea -cp "build/test-classes:${TEST_CP}" id.hoshisora.maps.CompanionTests
