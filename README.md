# Imitation Learning

## Overview
이 프로젝트는 UC berkley의 CS285 수업의 첫번째 homework인 Imitation Learning을 구현한 것

## Environment
<img width="256" height="256" alt="88aef1c1-cca1-4176-b28e-ed4a47505985" src="https://github.com/user-attachments/assets/953287a4-1516-42c9-8243-f259ab72cb3b" />

Push T 환경은 T자형 블록을 정해진 위치와 자세로 밀어 넣는 과제

## Methods
MSE와 Flow matching 정책을 사용했습니다.

### MSE policy
MSE policy는 state를 입력으로 받아 MLP를 통해 Action Chunk를 예측하는 방식

### Flow matching policy
Flow matching policy는 state와 Noise가 섞인 action과 시간 t를 입력으로 받아서 Neural Network가 Vector field를 예측함

이 Vector field를 이용해 Noise에서 Action Chunk를 생성하는 방식

## Results
MSE policy : https://forge.coreweave.com/wandb/lolcernje-yonsei-university/hw1-imitation/runs/mqyjy087?nw=nwuserlolcernje

Flow matching policy : https://forge.coreweave.com/wandb/lolcernje-yonsei-university/hw1-imitation/runs/ckhr1km4?nw=nwuserlolcernje
