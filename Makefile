.PHONY: build test vet run

build:
	go build -o agy-wrapper ./cmd/agy-wrapper

test:
	go test ./...

vet:
	go vet ./...

run: build
	./agy-wrapper
