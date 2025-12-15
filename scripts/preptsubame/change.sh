#!/bin/bash

find . -maxdepth 1 -name "*0.410*" | while read filepath; do mv "$filepath" "$(echo "$filepath" | sed 's/0\.410/0\.728/g')"; done

# find . -maxdepth 2 -name "*m20-0.728*" | while read filepath; do mv $filepath "$(echo "$filepath" | sed 's/m20/m10/g')"  ; done

# find . -maxdepth 2 -name "*m40-0.728*" | while read filepath; do mv $filepath "$(echo "$filepath" | sed 's/m40/m20/g')"  ; done

# find . -maxdepth 2 -name "*m80-0.728*" | while read filepath; do mv $filepath "$(echo "$filepath" | sed 's/m80/m40/g')"  ; done

# find . -maxdepth 2 -name "*m160-0.728*" | while read filepath; do mv $filepath "$(echo "$filepath" | sed 's/m160/m80/g')"  ; done

# find . -maxdepth 2 -name "*m320-0.728*" | while read filepath; do mv $filepath "$(echo "$filepath" | sed 's/m320/m160/g')"  ; done