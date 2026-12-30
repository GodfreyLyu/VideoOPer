# The lead's face

Read this page before you generate a portrait, start frame or video of the lead. Replace the text in square brackets with your own.

## Standard

- The character is **an adult of [age, for example about 30]** and looks that age.
- The face follows `[file name of the portrait]`, which is given as the face reference every time.
- Must have: [for example an oval face, straight brows, natural skin texture].
- Must not have: [for example nasolabial folds, hollow cheeks, a plastic or airbrushed look].

Once the portrait is chosen, add its path to `face.refs` in `videooper.json`. The face check needs it.

## Order

1. **Portrait.** State the age in the prompt. Ask the user to confirm age and likeness before you go on.
2. **Start frame.** Image 1 is the portrait, with the words "the person is the person in image 1". Place and clothing come from image 2. Say that the face and hair of image 2 must not be used. See [start_frame.txt](../../prompts/start_frame.txt).
3. **Pose.** In a speaking shot, the lead already has the head up and looks at the other person in the start frame. Do not go from a lowered head to a side view and then speak.
4. **Video.** Besides the start frame, give the portrait again as the face reference. See [speaking_video.txt](../../prompts/speaking_video.txt).
5. **Hardest part first.** Make the shots with speech or a turning head first, and the others after they are approved. Wrinkles often appear only in those frames and do not show in the start frame.
6. **Check the face.** Run `check_face.py`, then look at the frames with speech, turning and a lowered head. If the lead looks older or like someone else, stop.

After the first episode is approved, build an angle bank with `check_face.py film.mp4 --make-bank "FROM,TO,COUNT"`, so that side views and lowered heads can be compared later.
