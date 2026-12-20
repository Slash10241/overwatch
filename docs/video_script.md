# Overwatch: 5-minute video script

719 words, about 4:56 at 146 words a minute. The same text is in the speaker notes of each slide.

## 1. Title (0:00–0:18)

Hi. This is Overwatch, a drone security analyst. It watches a property through one docked drone, remembers what it has seen, and raises alerts with the evidence attached. I’ll show you how it works, how well it does, and where it falls short.

## 2. Problem (0:18–0:50)

Here’s the problem. A fixed camera always sees the same spot. A drone doesn’t. It sees one part of the site at a time, and it spends half of every hour on its dock, charging. So when a truck isn’t in the frame, there are two possible reasons. Either the drone looked and the truck had gone, or the drone was looking somewhere else. Mix those up, and you miscount visits and raise false alarms. Overwatch keeps them apart.

## 3. How it works (0:50–1:27)

Every frame goes through the same loop. The agent extracts people, vehicles, colours and actions. It updates its memory. It checks twelve alert rules, and then it indexes the frame so you can search it later. The alert rules are plain Python, with no language model in that path, so a strange description can’t talk the system out of an alert. The loop also closes. When an alert fires, the agent retasks the drone to watch that zone, and if the person leaves, it searches the zones next door.

## 4. Coverage-aware memory (1:27–2:06)

This is the core idea. Memory stores two things: what was seen, and which zones were in view at the time. Here’s a blue Ford F-150 at the garage in our simulated day. The filled dots are looks that found the truck. The hollow dots are looks that found it gone. In the gaps, nobody was looking. A simple memory, which assumes thirty minutes without a sighting means it left, turns this into four visits. Overwatch only ends a visit after two looks that don’t find the truck. So it gets two, which is correct.

## 5. One simulated night (2:06–2:40)

Let’s watch it work. This is the app, partway through a simulated day. At 23:56 the drone spots someone in a dark hoodie at the main gate, after hours. The drone stays to watch. At 00:01 it becomes loitering: four frames over five minutes, with no look in between that found them gone. At 00:12 someone in a dark hoodie is climbing the east fence with bolt cutters, and that’s critical. Every alert shows its reason, its evidence, and what to do next.

## 6. Questions and answers (2:40–3:18)

You can also ask questions in plain English. How many times did the blue F-150 enter? Two visits, with times. Was anyone at the main gate at ten past one? No, and the drone did look. Was anyone at the garage at half past midnight? The answer is “unknown”, because the drone wasn’t looking, and it tells you the last and next time it did. You can plug in a language model to phrase answers, but its version is discarded if it cites a frame or time that isn’t in the evidence.

## 7. Real footage (3:18–3:49)

It isn’t only simulation. This is real drone footage from the public MEVA dataset: 280 frames across three flights. A YOLO detector finds people about fifteen pixels tall, and each frame is lined up with a reference image, so the zones stay fixed to the ground as the camera moves. It counted a crowd of 70 at the main entrance, and an hour later it logged that the crowd had moved to the perimeter road.

## 8. Results (3:49–4:25)

This was tested on sixty randomised simulated days, where the true answer is known. With simple memory, only 1.7 percent of vehicles had their visits counted correctly, because every charging break looks like a departure. With coverage-aware memory it’s 100 percent, and false repeat-visit alerts drop from about nineteen a day to zero. Letting the agent steer the drone takes loitering precision from 85 to 98 percent. These runs assume a perfect detector, though. If it misses one object in ten, visit accuracy falls to about 92 percent.

## 9. Limits and next steps (4:25–4:56)

So what’s left? Mostly flight time. With the drone docked half of every hour, it catches 57 percent of loitering and 37 percent of fence climbs. Keep a drone in the air all the time, and the same agent catches about 93 percent of both. So the next steps are a second drone, and testing with realistic detector errors. That’s Overwatch: it knows what it saw, and what it didn’t look at. Thanks for watching.
