-- Lays out the mounted read-write DMG window: icon view, background, app on the left, Applications on the right.
-- usage: osascript Tools/dmg/layout.applescript <volume name>
-- Positions must match Tools/dmg/make_background.swift (arrow from x 250 to 388 at y 190; window 640×400).
on run argv
	set volumeName to item 1 of argv
	with timeout of 60 seconds
		tell application "Finder"
			tell disk volumeName
				open
				set current view of container window to icon view
				set toolbar visible of container window to false
				set statusbar visible of container window to false
				-- bounds include the title bar (~28 pt): content area is 640×400
				set the bounds of container window to {200, 120, 840, 548}
				set viewOptions to the icon view options of container window
				set arrangement of viewOptions to not arranged
				set icon size of viewOptions to 112
				set text size of viewOptions to 13
				set shows item info of viewOptions to false
				set background picture of viewOptions to file ".background:background.tiff"
				set position of item "Soroka.app" of container window to {160, 190}
				set position of item "Applications" of container window to {480, 190}
				close
				open
				update without registering applications
				delay 1
				close
			end tell
		end tell
	end timeout
end run
