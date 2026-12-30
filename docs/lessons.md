# Lessons

These come from making a few short episodes. Most of them were only tried once or twice, and models change quickly, so read them as reminders and not as rules.

## Faces

- **Wrinkles often appear only in the few frames with speech or a turning head.** The portrait and the start frame look fine, then the model adds nasolabial folds and hollow cheeks in those frames and the person looks ten years older. Test a speaking shot on its own first.
- **State the age in the prompt.** If you only describe the features, models tend to make the person look more mature.
- **A good start frame is cheaper than repairing the face later.** We tried several repairs. Asking only to "change the face, keep everything else" hardly changed it. A model that swaps people was acceptable for lowered heads and side views, but turned into an anime style when the person spoke to the camera. The most reliable way was a new start frame and a new take.
- **For a speaking shot, have the person already looking up at the other person in the start frame.** Going from a lowered head to a side view and then speaking fails most often.

## Motion and hands

- Give the model as few reference images as possible. One full still that matches the direction, scale and hand position at the start of the part works better than a collage or a close side view, which tend to change the pose or enlarge the person.
- One still for the start and one for the end keep the person from drifting.
- Clips often come back a few frames short. Align by the real number of frames, then measure the overall shift. Do not apply a fixed correction.
- Frame interpolation tears fingers. Repeat the previous frame rather than blending two.

## Sound

- A lip-synced clip may come back with the line a few tenths of a second late and with noise in it. Use your own clean recording, align it to the mouth again, and drop the sound that came back.
- Do not layer the version with sound and the dialogue tracks on top of each other.

## Color

- If a picture looks green and dark, check the color matrix first. Video without a BT.709 label may be converted as BT.601. The tools here read video without color labels as BT.709 with limited range, follow the labels when there are some, and label everything they write as BT.709.
- Solve the color of all clips together and encode once. Grading each clip before joining encodes it one extra time.

## Process

- After a test clip is approved, note the usable range and use it in the film. Do not make it again.
- Look at the edges of the frame. If the prompt mentions someone outside the frame, an arm or hair may creep in.
- When the picture changes, check dialogue and subtitles again. Do not reuse the offsets of the previous version.
