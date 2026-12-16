# ee_walk and wee_walk (GPU hypergraph random walks)
#   make                     # build with the default arch (sm_70)
#   make CUDA_ARCH=sm_89     # target GPU architecture
#   make test                # tiny end-to-end run
#   make verify              # check the walk against the analytic EE law
#   make clean

CUDA_ARCH ?= sm_70
NVCC      ?= nvcc

TARGET := ee_walk
SRC    := src/main.cu
HDRS   := include/hypergraph.hpp include/ee_walk.cuh

NVCCFLAGS := -std=c++14 -O3 -arch=$(CUDA_ARCH) -Iinclude

.PHONY: all clean test verify verify-weighted

all: $(TARGET) wee_walk

$(TARGET): $(SRC) $(HDRS)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

# Weighted walk
wee_walk: src/main_weighted.cu $(HDRS) include/weighted_walk.cuh
	$(NVCC) -std=c++17 -O3 -arch=$(CUDA_ARCH) -Iinclude src/main_weighted.cu -o wee_walk

verify-weighted: wee_walk
	./wee_walk data/example.hgr --maxcard 1000000 --verify --repeats 50
	./wee_walk data/example.hgr --maxcard 1000000 --verify --repeats 50 --alpha 1
	./wee_walk data/example.hgr --maxcard 1000000 --verify --repeats 50 --edge-weights tests/example_edge_weights.txt --alpha 0.5
	./wee_walk data/example.hgr --maxcard 1000000 --verify --repeats 50 --edvw tests/example_edvw_extreme.txt
	./wee_walk data/ibm01.hgr   --maxcard 1000000 --verify --repeats 25 --gamma-degree -2 --alpha 1

test: $(TARGET)
	./$(TARGET) data/example.hgr --steps 30 --walkers 64 -o example_walk.csv
	@echo "--- first rows of example_walk.csv ---"
	@head -8 example_walk.csv

verify: $(TARGET)
	./$(TARGET) data/example.hgr --maxcard 1000000 --verify --repeats 50

clean:
	rm -f $(TARGET) wee_walk example_walk.csv
