# Multi-stage build: compile the Vite app, then serve the static bundle with
# nginx, which also reverse-proxies /api and /static to the backend service
# (see nginx.conf) so the browser only ever talks to one origin.
FROM node:20-slim AS build
WORKDIR /app
COPY frontend/package.json ./
RUN npm install
COPY frontend .
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
