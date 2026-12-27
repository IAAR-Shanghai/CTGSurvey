.PHONY: all en zh
all: en zh

FLAGS = -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error
export BIBINPUTS := $(CURDIR):$(BIBINPUTS):

define compile
	mkdir -p build/$@
	$(1) $(FLAGS) -output-directory=build/$@ $(2).tex
	cd build/$@ && bibtex $(notdir $(2))
	$(1) $(FLAGS) -output-directory=build/$@ $(2).tex
	$(1) $(FLAGS) -output-directory=build/$@ $(2).tex
	$(1) $(FLAGS) -output-directory=build/$@ $(2).tex
	! grep -E 'There were undefined references|Citation .* undefined|Missing character:|Rerun to get cross-references right' build/$@/$(notdir $(2)).log
	cp build/$@/$(notdir $(2)).pdf ../CTG_Survey_$(3).pdf
endef

en:
	$(call compile,pdflatex,main,English)

zh:
	$(call compile,xelatex,chinese/main-zh,Chinese)
