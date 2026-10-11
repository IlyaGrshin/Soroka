# Helpers shared by the zsh scripts in Tools/: source "$root/Tools/lib.sh".
SOROKA_PROJECT_YML=${${(%):-%x}:A:h:h}/project.yml

# Domain of the model and update hosts (soroka-nest.<domain>, soroka-tail.<domain>): SOROKA_HOST_DOMAIN in project.yml.
host_domain() { sed -n 's/^ *SOROKA_HOST_DOMAIN: *//p' "$SOROKA_PROJECT_YML" | head -1; }
