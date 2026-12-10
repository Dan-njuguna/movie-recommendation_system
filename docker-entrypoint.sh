#!/bin/sh
# Container start: migrate the database and make sure a model is active, then run the command.
# Compose runs this step once in its `init` service and sets MRS_INIT_ON_START=0 elsewhere.
set -e

if [ "${MRS_INIT_ON_START:-1}" = "1" ]; then
    movie-recommender init
fi

exec "$@"
