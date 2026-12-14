# Twenty openings, three storytellers

[Back to the results](../README.md#story-quality) · [Score the models on held-out text](benchmarks.md#compare-language-models)

Each opening expands to show three continuations, including errors and unfinished sentences. The numbers beside each output give the two reviewers' scores. A, B and C identify the shuffled positions the reviewers saw.

| Model | Review 1 mean / 3 | Review 2 mean / 3 | Higher combined score than Booltree | Tied with Booltree |
| --- | ---: | ---: | ---: | ---: |
| Booltree 30M | 1.80 | 1.70 | — | — |
| TinyStories-33M | 2.80 | 2.70 | 17 | 3 |
| Raising-an-llm 30M base | 0.25 | 0.15 | 0 | 0 |

All models ran on a computer with the [same 20 openings](../benchmarks/prompts.txt), seeds 42060–42079 in order, temperature 0.62 and a limit of 128 new tokens or the first end-of-story token. The tokenizers and random number generators differ. An equal token limit can produce different amounts of text.

- **Booltree** used the [published weights](../models/booltree30.q8.json), C++ reference engine, Word guard on, Top P 1 and Min P 0. Each input line for `./reference models/booltree30.q8 0 sample` starts with the seed, limit, temperature in hundredths and guard flag. For example, `42060 128 62 1 One day, Daisy found a red mitten under a tree.`
- **Both references** used the [pinned checkpoints](benchmarks.md#compare-language-models) in FP32 on CPU with PyTorch 2.8 and Transformers 4.57.3. We prepended the start token and sampled from the full softmax with `torch.multinomial` and a freshly seeded CPU generator per opening.

We randomly shuffled the three outputs for each opening. Two instances of the same AI reviewer scored the unlabelled sets separately, one reading A to C and the other C to A. A **0** lost the opening immediately or was incoherent, **1** followed it briefly, **2** linked at least two events or statements and **3** sustained a readable sequence with consistent characters. The token limit did not require a complete ending.

This small check compares generation settings including the spelling guard. These prompts have been used before. The scores cannot establish human preference or isolate the effect of model size.

## Read the stories

<details>
<summary>1. One day, Daisy found a red mitten under a tree.</summary>

Seed 42060

**Booltree 30M** · C · 2 / 1

> One day, Daisy found a red mitten under a tree. Daisy wanted to show her mum and dad. She put the mitten on the mitten and looked at it. Daisy was very excited. She wanted to take it home.
>
> Daisy ran to the mitten. She picked it up and tried to put it in the mittens. Daisy's mum saw how sad Daisy was. She asked Daisy what she was doing. Daisy showed her mum the mitten again.
>
> Her mum told her it was okay. Daisy was very excited. She put the mitten on her red mitten and went home. Daisy was so happy she had found

**TinyStories-33M** · B · 3 / 2

> One day, Daisy found a red mitten under a tree. She thought it was pretty. She showed it to her friend, Tom. "Look, Tom! I found a red mitten!" she said.
>
> Tom looked at the mitten and said, "Wow, Daisy! That's a nice mitten. Can I have it?" Daisy thought for a moment and then said, "Yes, you can have it. I don't know if I can trust you to keep it safe."
>
> Tom took the mitten and put it on his hand. He felt warm and soft. Daisy smiled and said, "Now you can trust me to keep the red mitten safe."

**Raising-an-llm 30M base** · A · 0 / 0

> One day, Daisy found a red mitten under a tree. She had lived with her family, named Alpher, who had big dreams. She loved playing with her friends, climbing trees, and playing with her friends. One day, she found a shiny article in the library that made things look like something strange.
>
> "Hey everyone," said Mrs. Green, "why do you think it's wrong, Grandma? It doesn't matter."
>
> Amelia smiled and said, "Isn't it different from that? I'm not sure yet! But I am worried that people can stay safe and strong."
>
> "But I'm not sure what I'm

</details>

<details>
<summary>2. Ben wanted to give his little sister a</summary>

Seed 42061

**Booltree 30M** · C · 2 / 1

> Ben wanted to give his little sister a big hug. He said he would give her a hug and a kiss and a hug. Ben thought it was a good huge toy.
>
> One day, Ben saw a big box in the park. It was an old, rusty teddy bear. Ben wanted to give the teddy bear a hug. He asked his sister if he wanted to give her the teddy bear.
>
> Ben agreed. He said yes and gave the teddy bear to his sister. The teddy bear was happy. Ben said yes. He gave the teddy teddy bear to her and they went to the store.
>
> The next day, Ben went

**TinyStories-33M** · B · 3 / 3

> Ben wanted to give his little sister a surprise. He thought and thought, but he couldn't come up with a good idea. Then he saw a small hole in the ground. He put his hand in and pulled out a small box. He was so excited! He opened the box and found a little toy car. He was so happy, he hugged his sister and gave her a big kiss. His sister was so happy! She thanked Ben and gave him a big hug.

**Raising-an-llm 30M base** · A · 0 / 0

> Ben wanted to give his little sister a new friend, "Ben" name for a new movie that says "_Ben, 'Hypnolo."
> "We need a good story," said Ben, "what if we told you how to get a message, or you might want to know if the page is a good place to meet?"
> "Oh, look!" said the old man.
> "What's the name of the play? That's a very good story and's a bit of a story."
> "Well, I'm not sure of that, Cathy. You have a great time, Miss?"
> "I will

</details>

<details>
<summary>3. A little rabbit called Dot lived near a pond.</summary>

Seed 42062

**Booltree 30M** · B · 2 / 2

> A little rabbit called Dot lived near a pond. He was very excited to play in the pond near his house. Dot had a special surprise for his friend, a rabbit.
>
> "What is that?" asked Dot.
>
> "I'm going to go play with the pond and catch a fish," replied Dot. "Would you like to play with us?"
>
> Dot smiled. "Yes, please!" he said. "I will catch the fish!"
>
> So Dot and Dot watched the fish to the pond. They jumped and caught the fish. Dot smiled. He was so happy he had found the fish and lived happily ever

**TinyStories-33M** · A · 2 / 2

> A little rabbit called Dot lived near a pond. Dot was very stubborn and refused to go near the pond.
>
> One day, Dot's mom said, "Dot, if you don't come near the pond, you will get wet!" But Dot didn't listen and went to the pond.
>
> When Dot got near the pond, she saw some big, green frogs. Dot was so excited and wanted to catch them. But the frogs were too fast and the water was too deep.
>
> Dot's mom came and said, "Dot, if you don't come near the pond, the frogs won't be able to play with you. That

**Raising-an-llm 30M base** · C · 0 / 0

> A little rabbit called Dot lived near a pond. He was actually a tiny old bird, filled with all sorts of exciting things. One day, he came across a group of people called "Swanking Dot." It was a magical place where people could talk and learn about different things, just like how you might think your mom or daddy know how to tell you!
>
> Now, you might wonder, "What is a 'first'?" Well, imagine if your mom told you that you couldn't go around anymore. Just like how you might be leaf-huh, these are all part of something called "caucasia." Faith

</details>

<details>
<summary>4. Sam put his green truck in</summary>

Seed 42063

**Booltree 30M** · B · 1 / 2

> Sam put his green truck in his truck. He put it in his truck. Sam had a big truck. He liked to drive it around the house. He put the truck on the road and made it go fast.
>
> "Look, Sam, I have a truck!" Sam said. He took the truck and put it on the sidewalk. He put a green truck on the side of the road. He put it on a big truck. He liked to drive it around the house.
>
> Sam put the truck on the road and looked at it. He liked the truck. He wanted to try it. He put

**TinyStories-33M** · A · 3 / 3

> Sam put his green truck in the shade. He looked around and saw a big tree. He wanted to play there. He pushed his green truck to the tree. But the tree was too big and the green truck got stuck.
>
> Sam tried to pull the truck, but he couldn't. He felt sad. He sat under the tree and cried. The green truck was stuck in the tree. Sam had to wait for someone to help him. His mom came and saw the green truck. She said, "Don't worry, Sam. I will help you get your truck."
>
> Mom got a long stick and tried to pull the green truck out of

**Raising-an-llm 30M base** · C · 0 / 0

> Sam put his green truck in his hand and took his army. He had always been a child, but he had been able to keep his hands on his feet. In the first place, he was feeling a little bit better than he was.
>
> "How can I help?" he asked, "I'm a doctor."
>
> Oliver replied, "I'm going to teach you how to help you, but I don't want to be my doctor. It's a lot of work to help you do."
>
> Carlos went through many changes, sharing his ideas and experiences with the other peers. They noticed that Timmy was more enjoyable

</details>

<details>
<summary>5. "Look at my new boots!" said Kate.</summary>

Seed 42064

**Booltree 30M** · A · 2 / 2

> "Look at my new boots!" said Kate. She was so excited. She loved to explore her house.
>
> "I want to explore the world!" said Kate. She was so glad.
>
> The next day, Kate and her friends went to the park. They saw a big tree and they all wanted to climb it.
>
> Kate and her excitement went, but Kate was so happy. She smiled and said, "Yes! Let's climb the tree!"
>
> "Ok!" said her friends.
>
> They climbed up the tree and saw lots of yummy fruits. Kate and her friends were so happy. They all

**TinyStories-33M** · B · 2 / 2

> "Look at my new boots!" said Kate.
>
> "Wow, they look great!" said Jake.
>
> The two friends went outside to play in the park. Jake showed off his new boots and Kate was excited. They ran around, jumping and laughing.
>
> Then the sun went down, and it was time to go home. Jake and Kate said goodbye to each other and went home.
>
> Jake wore his new boots every day. He liked how they made him feel special and liked to show them off.
>
> The end.

**Raising-an-llm 30M base** · C · 0 / 0

> "Look at my new boots!" said Kate.
> "I'm going to be facing a ditch," he said. "I am your father, and I am here to help with the strange and wonderful things. I am the girl of my own."
> "But I have been doing it all in my life."
> "I've been here for a long time. I've been there at the plan. I've been thinking about my life and my life."
> "I've been thinking about my life, my father."
> "I am a good man, my life."
> "But I was really, very good, very funny."
> "I wanted to be

</details>

<details>
<summary>6. Once upon a time, a little bear wanted to</summary>

Seed 42065

**Booltree 30M** · B · 2 / 2

> Once upon a time, a little bear wanted to play a game. He wanted to play a game with the other bear. The little bear was so excited! He wanted to win a race.
>
> The bear was very excited. He asked his friends to join him and the bear was very good at running. He jumped and jumped as high as he could. He was so happy he won the race.
>
> Finally, the bear went to the race and got the game. He thanked the little bear for being so helpful. He was very happy and proud.
>
> The bear and the little bear were the best of friends. They won the race and were the best of

**TinyStories-33M** · C · 3 / 3

> Once upon a time, a little bear wanted to go on an adventure. He put on his favorite red hat and asked his mama bear to take him to a big mountain. Mama bear said yes and they set off on their journey.
>
> When they arrived, the little bear was amazed by all the trees and flowers. He wanted to explore, so he started running around. Suddenly, he saw something that made him stop. It was a big, red balloon! He quickly ran up to it and started to play with it.
>
> But then, the little bear started to feel uncomfortable. He had been running around too much, and his hat was getting too heavy. He

**Raising-an-llm 30M base** · A · 2 / 1

> Once upon a time, a little bear wanted to talk about how people felt when they were angry and frustrated. She asked her mom, "What does 'budy' mean?" Her mom explained, "It means there's a special idea in our minds that makes us feel happy and sad."
>
> Later that day, Later, the wise old owl, told her that it's called "pudgender." It means that if we are really scared or upset, our minds might have a big impact on our minds and bodies. This is called 'psychology,' which means taking care of our minds and body.
>
> Later that day

</details>

<details>
<summary>7. Tom had a blue ball with white spots.</summary>

Seed 42066

**Booltree 30M** · A · 2 / 2

> Tom had a blue ball with white spots. He loved to play with his ball in the park. He liked to throw the ball and show it to his friends. They played with the ball all day long.
>
> One day, Tom came to his friends who had a big smile. He liked his ball very much. He ran to the ball and picked it up. He threw it to his friend, Froggy. Froggy ran after Tom and grabbed the ball. She threw it to him and threw it back to Tom.
>
> "See, Tom, you did it!" he said. "You did it! You were very brave and kind

**TinyStories-33M** · B · 3 / 3

> Tom had a blue ball with white spots. He loved to play with his ball in the park. One day, he saw a big tree and thought it would be fun to play near it.
>
> While Tom was playing, he saw a small bird. The bird was sad because it could not find its way home. Tom wanted to help the bird, so he thought of a plan. He would lead the bird to its home. Tom and the bird walked together.
>
> As they walked, Tom showed the bird the way. The bird was happy and thanked Tom. They became good friends, and Tom was happy he could help his new friend.

**Raising-an-llm 30M base** · C · 0 / 0

> Tom had a blue ball with white spots.
> The Sun's being torn between 20 and 12 times as high as 250 degrees.
> Instead of torn to 360 degrees Fahrenheit, the stars (Figure 1:1) were easily torn apart in the sun, the sun's and the sun's sun.
> The Earth is approximately 2:30 miles below the moon.
> In the Earth's atmosphere the moon is on the moon.
> The Earth is the moon's most radical and beautiful universe in the Sun.
> The moon is about 300 feet tall, and the sun will be up there.
> The moon

</details>

<details>
<summary>8. The little bird flew into the kitchen and</summary>

Seed 42067

**Booltree 30M** · A · 2 / 2

> The little bird flew into the kitchen and saw a big bowl of sauce on the kitchen table. It was so yummy and it made the bird very happy.
>
> The bird flew up in the kitchen and flew around the room. It flew all around the room, looking for something to eat.
>
> Suddenly, the bird saw a big, blue kitchen. The bird was so happy and flew around, looking for a bowl of food.
>
> She flew back to the kitchen to find something that was so yummy. She flew around and saw lots of yummy food, so she flew around the bowl and started to eat. The bird felt so happy that she had found

**TinyStories-33M** · C · 3 / 3

> The little bird flew into the kitchen and saw the cookie jar. It was too big for its little beak, but the bird was happy to find a cookie. It flew down and ate the cookie. The end.

**Raising-an-llm 30M base** · B · 0 / 0

> The little bird flew into the kitchen and the bumpy bumpy.
> I noticed the bumpy about my amazing pastime.
>
> I couldn't wait to get to the park.
> I met a guy named Tom, whoever he was.
> I never thought it would be a joke.
> I didn't know him.
> We had to get him out of the police.
> - He's not gonna see us.
> - I'm sorry.
> - I didn't want to tell you.
> - What happened?
> - You're right.
> - I'm sorry.
> - No, no.
> No.
> I

</details>

<details>
<summary>9. Lily and her dad made a big paper star.</summary>

Seed 42068

**Booltree 30M** · C · 2 / 2

> Lily and her dad made a big paper star. Lily was very happy. She wanted to star in the sky. She saw a big paper on the ground. It was pretty and sparkly. She picked it up and put it on her paper.
>
> "Look, dad, I made a pretty star!" Lily said.
>
> "Wow, that's very pretty!" dad said. "Can I see it?"
>
> Dad smiled and gave her a hug. He gave her a big hug.
>
> Lily smiled too. She loved her dad. She wanted to star again.
>
> They took turns to star and blast off into the

**TinyStories-33M** · A · 3 / 3

> Lily and her dad made a big paper star. Lily loved the star so much and wanted to keep it forever. Her dad said, "That star is very special, it has a lot of value to you." Lily didn't understand what that meant, but she knew it was something good.
>
> Later that day, Lily's mom came home with a surprise. She gave Lily a new toy that was very attractive. Lily was so happy and hugged her mom. She said, "Thank you, mommy! This toy is so cool!" Her mom smiled and said, "I'm glad you like it, Lily."

**Raising-an-llm 30M base** · B · 0 / 0

> Lily and her dad made a big paper star.
>
> One sunny afternoon, while playing with his friends, he noticed something strange - a big, straight-of-the-story washing machine! They wanted to learn how things worked and where it came from.
>
> "Hey, what are you doing?" asked Mr. Johnson.
>
> Mr. Johnson smiled. "Well, let me tell you about something called 'slipoppad'. It's a special kind of glass that helps us get our homes and homes. It helps us to see how the air works."
>
> Curious, Grandma Mr. Johnson continued, "These are special coins

</details>

<details>
<summary>10. One morning, Max heard a noise in his</summary>

Seed 42069

**Booltree 30M** · A · 2 / 2

> One morning, Max heard a noise in his bedroom. He looked around and saw a big box in the backyard. Max was very excited and wanted to do something special.
>
> Max opened the box and saw something shiny in the corner of his bedroom. It was a big, round pie! He was so excited he quickly opened the box. Inside was a big box of candy.
>
> Max was so excited and he quickly opened it. Inside, he found lots of candy! He was so happy he could share all the candy with his friends. He opened the box and found lots of delicious candy. Max was so excited that he ran back to his house

**TinyStories-33M** · C · 3 / 3

> One morning, Max heard a noise in his room. He went to see what it was. He saw a big box. Max was curious. He opened the box. Inside the box, there was a toy motor. Max was happy.
>
> Max took the toy motor outside to play. He put the motor on the ground. Max pushed the motor fast. The motor went "vroom, vroom!" Max was having fun. He pushed the motor faster and faster.
>
> But then, Max's friend, Lily, came to play. Lily saw the motor and wanted to play too. Max and Lily played with the motor together. They had a great time. Max

**Raising-an-llm 30M base** · B · 1 / 1

> One morning, Max heard a noise in his heart. He looked at the clouds and saw a strange noise. "I heard you're upset because my little voice is too cool, but I'm not going to feel any sad. I'm not sure of it this morning."
>
> Max wandered off the water, and he heard a loud noise coming from the river. He took a deep breath and took a deep breath before he came across a loud breeze. "How can I help you tell me how I can play?" he asked.
>
> Max looked up from his face. "I like it!" he exclaimed. "I want to make a list of

</details>

<details>
<summary>11. A small dog named Chip sat by the gate.</summary>

Seed 42070

**Booltree 30M** · A · 1 / 1

> A small dog named Chip sat by the gate. Chip was very small and he loved to play in the gate. Chip had a scary world of voices and a big gate.
>
> One day, Chip saw a small house in the woods. It was a small house with a big window. Chip decided to explore the house.
>
> Chip sat with Chip and ran off to the house. He had a big surprise for Chip. He used his hands to make a door with a key. Chip was so proud of his house.
>
> Little Chip had a lot

**TinyStories-33M** · B · 2 / 2

> A small dog named Chip sat by the gate. He was very alert. He saw a big cat outside the gate. The cat wanted to play. Chip knew the cat was bad. He wanted to warn the cat.
>
> "Go away, cat!" Chip barked. But the cat did not listen. The cat jumped at the gate. The gate closed with a loud noise. The cat was scared.
>
> The big cat chased Chip. Chip ran away fast. The cat caught Chip. The cat took him away. Chip was sad. He could not help the cat. The gate was bad.

**Raising-an-llm 30M base** · C · 0 / 0

> A small dog named Chip sat by the gate. He wanted to talk about the name of his favorite man. His name was Kipchantn Banner, the famous Tipes-dad, who had a heart attack on the Kipesnad people. His family was Kipeschile, on his way to the village, and his daughter, South Star, who had been the famous Kippeler, was appointed by the Tipespie Huilmann.
> He had been the first to study the village, which was the name of the Tipesmanler, a poet and man who lived

</details>

<details>
<summary>12. Mia was happy because her grandpa had</summary>

Seed 42071

**Booltree 30M** · C · 2 / 2

> Mia was happy because her grandpa had given her to a big piece of paper and a grape. Mia was so excited that she quickly ran to her grandpa's house. She asked her grandpa if she wanted to give him a big hug.
>
> Grandpa said yes and Mia and grandpa went to the store. When they got there, they had to buy a new piece of the big piece of paper. Mia was very excited. She asked the grandpa to give her a big hug and said, "Yes, I want to give you a big piece."
>
> They took the piece to

**TinyStories-33M** · B · 3 / 2

> Mia was happy because her grandpa had given her a big surprise. He was going to tell her a story about a magic dragon. Mia was excited to hear the story and asked her grandpa to tell her the story.
>
> Grandpa began to tell the story about a little boy named Tim. Tim was a little scared because he had never seen a dragon before. Grandpa told Tim that the dragon had a big lung, but it could breathe fire and fly high in the sky. Tim was not sure, but he was not scared anymore.
>
> As the story went on, Mia started to understand. She was happy to hear Tim's story and they both smiled

**Raising-an-llm 30M base** · A · 1 / 0

> Mia was happy because her grandpa had a new friend.
> And so she decided to take a look at his father.
> His grandmother, known in the land, had been born in the Pacific Ocean.
> The young women were all so very different.
> The children were very much happy.
> You know, they were really great.
> They were a little girl, and they were very beautiful.
> And you decided to go to the market for a while?
> You know, maybe you could find a thing, but you could make a difference for the girl in the tree.
> You know, I think she would be happy.
> So you'd be

</details>

<details>
<summary>13. Lucy found a tiny snail on her bike.</summary>

Seed 42072

**Booltree 30M** · B · 2 / 1

> Lucy found a tiny snail on her bike. She wanted to take it home with her, so she grabbed it and ran to her bike.
>
> "Me too!" Lucy said, smiling.
>
> Suddenly, a tiny snail appeared. Lucy was surprised and asked the snail, "Can I take a look at this snail?"
>
> The snail replied, "No, Lucy. I am not afraid of the snail. He's a good snail."
>
> Lucy was sad but she was also curious. She walked closer to the snail and said, "Hello! I'm Lucy.

**TinyStories-33M** · A · 3 / 3

> Lucy found a tiny snail on her bike. She was very excited and wanted to show it to her mom. She quickly put the snail in her bike and started to speed down the path.
>
> At the end of the path, she saw a big tree. She stopped and looked around. She saw a big hole in the tree. The hole was very deep. Lucy wanted to climb the tree, but she was scared. She took a deep breath and started to climb.
>
> As she climbed, she felt tired. She was very high up and could not go any further. Lucy was sad and scared. She tried to slow down, but she was too tired. She

**Raising-an-llm 30M base** · C · 0 / 0

> Lucy found a tiny snail on her bike.
> Llace, you know what?
> I think I'm a mouse.
> I don't know how to tell you.
> I don't know what you're up to, but you're just like the one with all the stars.
> I mean, I mean, the blue, the only thing I like to know is, is that I don't think you can, you don't have to.
> Yeah, I'm gonna send you a second book in the book, okay?
> I'm gonna write you up, you know, maybe I just want you to get us a letter from you.
> Yeah

</details>

<details>
<summary>14. Two little ducks went to the park to</summary>

Seed 42073

**Booltree 30M** · A · 1 / 1

> Two little ducks went to the park to play. Two ducks were playing in the park. Suddenly, Two little ducks came up to them and they all started to quarrel. Two, who didn't want to share, they were getting more and more confused. Two fish, a ducks and a fish. They were all very cheerful. Twisty was confused, but Twist was still frightened.
>
> Twisty said, "Let's take turns playing with the ducks. They are not good at playing with animals." Twisty smiled and said

**TinyStories-33M** · C · 3 / 3

> Two little ducks went to the park to play. They saw a big pond with many fish swimming in it. The little ducks were happy and wanted to play in the water. They took off their shoes and socks and stepped into the pond. The water was cold and wet, but they didn't mind because they were having so much fun.
>
> Suddenly, a frog appeared and said, "Hello, little ducks. Do you want to play with me?" The little ducks were surprised and said, "Yes, we want to play with you!" The frog was very generous and said, "I have some snacks in my pocket, would you like some?" The little ducks were

**Raising-an-llm 30M base** · B · 0 / 0

> Two little ducks went to the park to see the name of the park. They were both busy with their old pants and the little squirrels, and their families came running work through the most exciting news. It was a great storm, so it looked like a big fire.
>
> "I wonder how it could have been done in the first place?" asked the children.
>
> "I wonder how many of them are there?" asked little ones, shoved them as if they had never been shorter than before.
>
> "Oh, I heard so many people take off now," said the old man, "the bird has become a blooming

</details>

<details>
<summary>15. "Where is my hat?" asked a boy named Dan.</summary>

Seed 42074

**Booltree 30M** · B · 2 / 2

> "Where is my hat?" asked a boy named Dan. Dan smiled and said, "I want to go on a walk!"
>
> Dan looked around the park and saw a big tree. He picked it up and looked at it. Dan was amazed by the tree. He decided to try it.
>
> Dan picked the hat and put it on his head. Dan smiled. He looked around and said, "Watch this!" Dan picked up the hat and looked around. He saw a boy playing with a big red hat. He smiled and said, "Let's play!"
>
> The boy was so happy, he wanted to play with Dan

**TinyStories-33M** · A · 2 / 2

> "Where is my hat?" asked a boy named Dan.
>
> "I permit you to wear the hat," said Ben.
>
> The boy put on the hat and they played together. They had so much fun!
>
> Later, they met an old man who was deaf. They tried to talk to him, but he couldn't hear them. They showed him the hat and he smiled.
>
> The boy asked, "Can I wear the hat too?"
>
> "Of course," said Ben, and he wore the hat. They all played together and had a great time.

**Raising-an-llm 30M base** · C · 0 / 0

> "Where is my hat?" asked a boy named Dan.
> "I made a pile of it!"
> "I don't know how to make it," said Dan.
> "How do you do it?"
> "I'm going to give it to you," said Dan, "and I don't know what to do."
> "I don't know my name, but I don't know why you'll come and see me. You'll see."
> "I've got to get some clothes in there, I can't. I have to pay for the rain."
> "And I like to go there," said Dan.
> "You don't want to

</details>

<details>
<summary>16. Emma put three little shells in her</summary>

Seed 42075

**Booltree 30M** · B · 2 / 2

> Emma put three little shells in her room. She was feeling very excited when she saw something she had never seen before. She ran to the shells and saw something that made her very excited. It was a beautiful orange shell!
>
> Emma was so excited that she couldn't wait to take it home to show her family. She put on the shell and ran off to find her family.
>
> When she got home, Emma was very excited to show her dad her new shells. She put them in the big, orange shells and then ran off into the sky.
>
> Now Emma had a beautiful place to show

**TinyStories-33M** · C · 3 / 3

> Emma put three little shells in her bucket. She was excited to take them to the beach.
>
> As she walked, she felt something slimy on her feet. She looked down and saw a slimy snail. She had never seen a snail before. She thought it was so cool!
>
> When Emma got to the beach, she put her bucket down. She started to fill it with sand. She scooped and scooped until the bucket was full. She was so excited to take her bucket home.
>
> When she got home, Emma put her bucket on her shelf. She was so proud of herself for filling it up with so much fun

**Raising-an-llm 30M base** · A · 0 / 0

> Emma put three little shells in her garden, and she had a big, beautiful, yellow face. She would sing the yellow clothes, and when she saw the birds, the birds were taught to her, and the kids were amazed. One sunny afternoon, her friend Amy read a book about photography.
>
> "Hi, you guys," said Mr. Brand, "and we want to make sure our own ideas come to our lives."
>
> Owl replied, "Well, my dear, imagine if you could see the sky, and your thoughts would be a map or idea."
>
> Curious, Amy's eyes widened. "What

</details>

<details>
<summary>17. The kitten saw a yellow leaf on the bed.</summary>

Seed 42076

**Booltree 30M** · B · 2 / 2

> The kitten saw a yellow leaf on the bed. It looked very pretty! The kitten was so happy.
>
> The kitten decided to go outside and play. The kitten saw a yellow leaf and decided to pick it up.
>
> "Look, a yellow leaf!" said the kitten.
>
> The big kitten looked up at the leaf. It was very pretty.
>
> Inside the leaf, the kitten found a yellow flower. It was so pretty! The kitten felt happy and safe with the pretty leaf.

**TinyStories-33M** · C · 3 / 3

> The kitten saw a yellow leaf on the bed. It wanted to pick it up. The kitten jumped on the bed and tried to catch the leaf.
>
> The kitten's friend, a little boy, saw the kitten trying to catch the leaf. The boy said, "Stop, kitten! Don't catch the leaf. It's not nice." The kitten listened to the boy and stopped trying to catch the leaf.
>
> The boy and the kitten played together all day. They had lots of fun. The kitten learned that it's better to be nice and play with friends than to catch things. And the boy and the kitten became best friends forever.

**Raising-an-llm 30M base** · A · 0 / 0

> The kitten saw a yellow leaf on the bed.
> The same way you can imagine a fine-looking retreat, or a rather old family.
> Slowly fall to the raptine.
> Slowly knock his skin.
> One of the best.
> The best thing to do here is to eat.
> I do not need a good drink.
> There is a connection to the world.
> I have always loved you.
> I want you to play it.
> Sit down.
> I have to go.
> I can't do it.
> I can't feel it.
> I can't believe it.
> Don't

</details>

<details>
<summary>18. When Jack opened his lunch box, he saw</summary>

Seed 42077

**Booltree 30M** · A · 2 / 2

> When Jack opened his lunch box, he saw a big box. He opened it and saw something shiny in the corner of the room. He opened the box and saw a shiny stone with a shiny star. Jack wanted to touch it, but it was too high up. He tried and tried, but it wouldn't budge.
>
> Jack had an idea. He opened his box and found a shiny rock. He picked it up and held it in his hands. The rock was so shiny and beautiful that Jack tried to lift it, but it didn't work. Jack was so sad. He wanted to pull the rock out of the box.
>
> So

**TinyStories-33M** · B · 3 / 3

> When Jack opened his lunch box, he saw a big, juicy, red apple. He took it out of the box and started to chew on it. Suddenly, Jack heard a voice. It was his mom. She said, "Jack, why don't you share the apple with me?" Jack felt very guilty because he knew he should share with his mom. So, he happily agreed and shared the apple with his mom. They both enjoyed the apple and had a great time together.

**Raising-an-llm 30M base** · C · 0 / 0

> When Jack opened his lunch box, he saw the silly book that was the most iconic of American movies. He had been reading up on the screen with his friend Mrs. Johnson, a curious teacher who had been staring at the most ancient and lonely books in her life. She knew that she would be taking a little bit of paper to make the book.
>
> "I'm sorry, sir," she said, "I don't know what it means to be a pity, but I don't know how to make it, but I need to tell you this."
>
> A man named Mr. Johnson smiled warmly and said, "Well, my dear

</details>

<details>
<summary>19. One day, a little girl named Beth got a doll.</summary>

Seed 42078

**Booltree 30M** · A · 2 / 2

> One day, a little girl named Beth got a doll. Beth was very happy to see it. She wanted to keep it forever. So, Beth asked her dad to keep it safe. He said, "Let's go to the park and make a big dollhouse!"
>
> Beth was excited. She asked her dad if he could play with her dollhouse. He said yes and Beth was so happy. She hugged her dollhouse and asked her dad for help. They said yes and they went to the park.
>
> Beth gave the dollhouse her dollhouse to keep her safe. She smiled and thanked

**TinyStories-33M** · C · 3 / 3

> One day, a little girl named Beth got a doll. It was a pretty doll with long hair and a pink dress. She loved her doll very much.
>
> Beth was playing with her doll when she saw a boy named Tom. Tom was upset because he lost his toy car. Beth wanted to help Tom feel better. She said, "Don't be upset, Tom. We can find your toy car together."
>
> Tom smiled and they looked for the toy car. They found it under a big tree. Tom was very happy and said, "Thank you, Beth!" They became good friends and played together every day.

**Raising-an-llm 30M base** · B · 1 / 1

> One day, a little girl named Beth got a doll. She would take her home and give her a walk. One day, Beth came to see Beth who had a special game called "Beth." Beth had a special job that made him feel better. He created a new game that made him feel better, too!
>
> Beth wanted to go on a race. She would meet in a nearby park where he would go on a picnic. So, he asked Beth about his new job. He showed them his favorite game, which was the big game on the canyons and the team. Beth looked at Beth's hand.
>
> Beth

</details>

<details>
<summary>20. The little pig was afraid of the sound of</summary>

Seed 42079

**Booltree 30M** · B · 1 / 1

> The little pig was afraid of the sound of a pigeon. He was afraid that he wanted to eat his pigeons. He hopped away as fast as he could and he found a nice spot to eat his favorite fruit.
>
> The pigeon was so happy! He ran back to his house with a big smile on his face. He worked hard and kept eating the fruit until his friends were so excited.
>
> When he got home, he was so proud of himself. He had been so excited about his pigeons! He thanked them for the wonderful pigeons and said goodbye.
>
> The pig

**TinyStories-33M** · C · 3 / 3

> The little pig was afraid of the sound of thunder. He was too scared to go outside and play. He stayed inside and watched the rain from his window. He wished he could go outside and play.
>
> One day, he heard the noise of thunder outside. He was so fearful that he ran to his mommy's room. His mommy told him not to worry and gave him a big hug. She told him that the thunder was just a big truck driving by.
>
> The little pig was still scared, but he felt better knowing that his mommy was there to protect him. He knew that whenever he was scared, his mommy would be there to give

**Raising-an-llm 30M base** · A · 0 / 0

> The little pig was afraid of the sound of a known company known as the Fashion Fashion. The architect called her “Kindergarten,” which is the ring-catter of the Fashion of the Fashion Fashion. In response, he proves the Fashion Fashion Fashionist, the Fashionist Fashionist, a group of the Fashion Dictionary, and the Fashionist Fashionist.
> By the end of the Brief Intersecutor, both Jefferson and Fashionist have gathered the three-page scans of the

</details>
