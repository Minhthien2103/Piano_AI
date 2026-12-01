- UI same as GEMINI website (history bar and on the left); main in the middle turn into the chat, upload sheet, ...; and on the right like a toolbar to open the score of that sheet, the piano roll (It will full window when click in), a pitch-tracking live fuction, ...
- Animation on the UI should be smoother (Like your Gemini website all the animation when toggle the sidebar or click on anything, ...), right now it too hardy
- While the piano rolling, it would be better if the sheet user upload appear at the right side and a bar appear will run through that sheet and sync with the note played on the roll (Easier to tracking the played song on the sheet)
- The SLM not only talking about the provided sheet, it can suggest also (Like suggest some similar songs to the provided or finding some related song to the user favorite, ... For example: User query "Tôi thích đánh bài Vết mưa, tìm cho tôi các bài mà có kiểu đánh giống vậy" -> It should also suggest some similar genres song)
- It should has a shop/market thing like where people can go there and select the available song we have (Those .xml will be ready in our Database) so they can learn it immediately instead finding the sheet and give it to us
- Add SMT++ model as a (ProMax model, it has better accuracy then both the HOMR and Audiveris. Current SMT++: https://huggingface.co/PRAIG/smt-fp-grandstaff/tree/main)
- Deploy to a GPU server (Modal website GPU server - free 30$/month)
- Learning mode (Change the working method of the piano roll: It roll until note touch the keyboard, at that moment: It waiting until hear the exact note has been played from user, then the roll continue to roll to the next note -> Should need a better and faster note processing in the back)


