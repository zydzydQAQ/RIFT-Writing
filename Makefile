LATEX    := pdflatex
BIBTEX   := bibtex
MAIN     := main
LATEX_FLAGS := -interaction=nonstopmode -halt-on-error
TEX_DEPS := $(MAIN).tex $(wildcard body/*.tex) ref.bib

.PHONY: all pdf check clean distclean

all: $(MAIN).pdf

pdf: $(MAIN).pdf

$(MAIN).pdf: $(TEX_DEPS)
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex
	$(BIBTEX) $(MAIN)
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex

check: $(MAIN).pdf
	@echo "=== OSDI '27 Quality & Format Check ==="
	@python3 -c 'import re, subprocess, sys; log = open("$(MAIN).log", errors="ignore").read(); overfull = re.findall(r"Overfull \\hbox.*", log); undef = re.findall(r"(?:Reference|Citation) .* undefined|There were undefined references", log); pages_txt = [p for p in subprocess.check_output(["pdftotext", "$(MAIN).pdf", "-"], text=True, errors="ignore").split("\f") if p.strip()]; total_pages = len(pages_txt); ref_page = next((i for i, t in enumerate(pages_txt, 1) if re.search(r"(?m)^References\s*$$", t)), None); body_pages = (ref_page - 1) if ref_page else total_pages; print(f"Overfull hboxes : {len(overfull)}"); [print("  ", o) for o in overfull[:20]]; print(f"Undefined refs  : {len(undef)}"); [print("  ", u) for u in undef[:20]]; print(f"Total PDF pages : {total_pages}"); print(f"Main body pages : {body_pages} (OSDI limit <= 12, References start: p.{ref_page})"); sys.exit(1 if (body_pages > 12 or overfull or undef) else 0)'

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).toc $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz \
	      body/*.aux

distclean: clean
	rm -f $(MAIN).pdf
