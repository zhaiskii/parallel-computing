CXX = g++
WARN = -Wall -Wextra
LDLIBS = -lblas
SRC = compiled_code.cpp

all: compiled_code compiled_code_O0 compiled_code_O2 compiled_code_O3 compiled_code_native

compiled_code: $(SRC)
	$(CXX) $(WARN) -O3 $(SRC) -o $@ $(LDLIBS)

compiled_code_O0: $(SRC)
	$(CXX) $(WARN) -O0 $(SRC) -o $@ $(LDLIBS)

compiled_code_O2: $(SRC)
	$(CXX) $(WARN) -O2 $(SRC) -o $@ $(LDLIBS)

compiled_code_O3: $(SRC)
	$(CXX) $(WARN) -O3 $(SRC) -o $@ $(LDLIBS)

compiled_code_native: $(SRC)
	$(CXX) $(WARN) -O3 -march=native $(SRC) -o $@ $(LDLIBS)

clean:
	rm -f compiled_code compiled_code_O0 compiled_code_O2 compiled_code_O3 compiled_code_native

.PHONY: all clean
