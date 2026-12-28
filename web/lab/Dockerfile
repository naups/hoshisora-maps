FROM oven/bun:1.5.0 AS bun
FROM mcr.microsoft.com/playwright/python:v1.62.0-noble
COPY --from=bun /usr/local/bin/bun /usr/local/bin/bun
RUN python -m pip install --no-cache-dir playwright==1.62.0
WORKDIR /app
COPY web/package.json web/bun.lock /app/web/
RUN cd /app/web && bun install --frozen-lockfile --production
COPY web/lab/ /app/web/lab/
COPY target/block-lab/ /app/target/block-lab/
ENV BLOCK_LAB_HOST=0.0.0.0
USER pwuser
EXPOSE 8136
CMD ["bun", "web/lab/server.ts"]
