# Assignment 5: Reinforcement Learning

## Part 2: Theory

### Question 1

The vocabulary is {I, like, pizza}. At every step, each word has probability 1/3 under the uniform random policy. Words can repeat, and their order matters. The only rewarded sentence is [I, like, pizza], which receives +10. All other complete sentences receive 0. Since the discount factor is 1, there is no discounting.

**1. All possible 1-word and 2-word states**

There are 3 possible 1-word states:

- [I]
- [like]
- [pizza]

There are 3 × 3 = 9 possible 2-word states:

- [I, I], [I, like], [I, pizza]
- [like, I], [like, like], [like, pizza]
- [pizza, I], [pizza, like], [pizza, pizza]

**2. Terminal states and non-zero rewards**

There are 3 choices for each of the 3 positions, so the number of terminal states is:

N = 3 × 3 × 3 = 3³ = **27**.

Exactly **1 terminal state**, [I, like, pizza], gives a non-zero reward of +10. The remaining 27 − 1 = **26** terminal states give 0.

**3. Value functions under the uniform random policy**

Since only the goal sentence receives a reward,

V(s) = 10 × P(reaching [I, like, pizza] | current state s) + 0 × P(any other outcome | s).

**(a) Empty state, s₀ = [ ]**

The agent must choose I, then like, then pizza:

P(goal | [ ]) = (1/3)(1/3)(1/3) = 1/27.

**V([ ]) = 10 × 1/27 = 10/27 ≈ 0.3704.**

**(b) s₁ = [I]**

The first word is already correct. The remaining words must be like and then pizza:

P(goal | [I]) = (1/3)(1/3) = 1/9.

**V([I]) = 10 × 1/9 = 10/9 ≈ 1.1111.**

**(c) s₂ = [I, like]**

Only the final word remains. It must be pizza:

P(goal | [I, like]) = 1/3.

**V([I, like]) = 10 × 1/3 = 10/3 ≈ 3.3333.**

**(d) s₃ = [I, pizza]**

The second word is already incorrect. Appending one more word cannot change it, so the goal sentence is unreachable:

P(goal | [I, pizza]) = 0.

**V([I, pizza]) = 10 × 0 = 0.**

### Question 2

**1. Q-learning update rule**

Q_new(s, a) = Q_old(s, a) + α[r + γ max_a′ Q_old(s′, a′) − Q_old(s, a)].

Here, α is the learning rate, r is the immediate reward from the transition, γ is the discount factor, and max_a′ Q(s′, a′) is the largest estimated action value at the next state.

**2. Update Q([I], like)**

Taking action like in state [I] leads to s′ = [I, like]. This is a 2-word state, so the episode has not ended. Because rewards are given only after the third word, the immediate reward is **r = 0**.

The supplied values are:

- Q_old([I], like) = 1.0
- α = 0.5
- γ = 1
- max_a′ Q_old([I, like], a′) = max(1.0, 0.5, 2.0) = 2.0

First calculate the target:

Target = r + γ max_a′ Q_old(s′, a′) = 0 + 1 × 2.0 = 2.0.

Then calculate the temporal-difference error:

TD error = Target − Q_old(s, a) = 2.0 − 1.0 = 1.0.

Finally, apply the update:

Q_new([I], like) = 1.0 + 0.5[0 + 1 × 2.0 − 1.0]

= 1.0 + 0.5 × 1.0

= **1.5**.

Only this state-action pair is updated. The other two values at [I] remain Q([I], I) = 1.0 and Q([I], pizza) = 0.5. This update uses the supplied current estimates at [I, like]; it does not substitute the eventual terminal reward of +10 for the immediate reward.
