FROM golang:1.27.5-alpine@sha256:5f45016684b61f62471a0fb44e9f5db16a4583df2cd2897c8e601123415c124d AS builder

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN CGO_ENABLED=0 GOOS=linux go build -o websearch-mcp ./cmd/websearch-mcp

FROM alpine:3.23@sha256:5b10f432ef3da1b8d4c7eb6c487f2f5a8f096bc91145e68878dd4a5019afde11

# The apk version constraint fails the build when the pinned alpine
# image's repository offers a CA bundle older than the CVE-2026-111943 fix.
RUN apk --no-cache add 'ca-certificates>=20261020-r0'

WORKDIR /app

COPY --from=builder /app/websearch-mcp .

EXPOSE 8089

ENTRYPOINT ["./websearch-mcp"]
