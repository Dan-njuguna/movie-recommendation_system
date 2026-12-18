FROM node:24-bookworm-slim AS build

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY frontend/tsconfig.json frontend/eslint.config.js ./
COPY frontend/src ./src
RUN npm run build

FROM nginx:stable-alpine AS development
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY src/mrs/api/static/index.html /usr/share/nginx/html/index.html
COPY src/mrs/api/static/style.css /usr/share/nginx/html/static/
COPY --from=build /app/src/mrs/api/static/app.js /usr/share/nginx/html/static/app.js

FROM caddy:2-alpine AS production
COPY Caddyfile /etc/caddy/Caddyfile
COPY src/mrs/api/static/index.html /srv/index.html
COPY src/mrs/api/static/style.css /srv/static/
COPY --from=build /app/src/mrs/api/static/app.js /srv/static/app.js
