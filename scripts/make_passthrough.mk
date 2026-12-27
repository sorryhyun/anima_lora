# `make <target> -- --flag value`: everything after the `--` goes to the target, quoting
# kept. Included by this Makefile and by anima_research's.
#
# make itself reads those words as more targets (and `--lr=1e-4` as a variable), so they
# are taken from its own argv in /proc: TAIL is what follows the first `--`, shell-quoted,
# and HEAD what precedes it. Without /proc (native Windows, macOS) TAIL is rebuilt from the
# target list once one of them starts with `-`: `--flag=value` moves to the end and a value
# with spaces needs ARGS.
#
# An upper-case NAME=value after the `--` stays a make variable (PRESET=low_vram).

_SQ := '
_sh_quote = -e "s/'/'\\\\''/g" -e "s/.*/'&'/"
ifneq ($(wildcard /proc/self/cmdline),)
HEAD := $(shell sed -z -e '/^--$$/,$$d' $(_sh_quote) /proc/$$PPID/cmdline | tr '\0' ' ')
TAIL := $(shell sed -z -e '1,/^--$$/d' -e '/^[A-Z][A-Z0-9_]*=/d' $(_sh_quote) /proc/$$PPID/cmdline | tr '\0' ' ')
else
HEAD := $(_SQ)$(firstword $(MAKECMDGOALS))$(_SQ)
TAIL := $(filter --%,$(MAKEOVERRIDES))
ifneq ($(TAIL)$(filter -%,$(MAKECMDGOALS)),)
TAIL := $(wordlist 2,$(words $(MAKECMDGOALS)),$(MAKECMDGOALS)) $(TAIL)
endif
endif

ifneq ($(strip $(TAIL)),)
ifeq ($(findstring $(_SQ)$(firstword $(MAKECMDGOALS))$(_SQ),$(HEAD)),)
$(error Put the target before the `--`: make <target> -- --flag value)
endif
endif

# Non-empty when $@ is a word of TAIL that make took for a target: its recipe does nothing.
is_tail_word = $(if $(strip $(TAIL)),$(if $(findstring $(_SQ)$@$(_SQ),$(HEAD)),,1))

# No remaking of this file through the includer's catch-all.
$(lastword $(MAKEFILE_LIST)): ;
