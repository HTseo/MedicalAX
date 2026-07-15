export type CategorizedExample = {
  category: string;
  question: string;
  sampleAnswer: string;
};

// 실데이터(76명, healthy 66/resp_illness_not_identified 5/no_resp_illness_exposed 5,
// 인도 70/캐나다 3/미국 2/아르헨티나 1 등) 기준으로 작성된 예시 답변.
// 실제 조회 결과는 '자연어 질의' 탭에서 실시간 SQL 실행으로 확인할 수 있다.
export const TEXT2SQL_EXAMPLES: CategorizedExample[] = [
  // 1. 인구통계 분포
  {
    category: "인구통계 분포",
    question: "전체 참여자는 몇 명이고 성별 분포는 어떻게 되나요?",
    sampleAnswer: "전체 참여자는 76명이며, 남성 59명(약 77.6%), 여성 17명(약 22.4%)으로 남성 비중이 훨씬 높습니다.",
  },
  {
    category: "인구통계 분포",
    question: "나이대별 참여자 수는 어떻게 분포되어 있나요?",
    sampleAnswer: "26-35세가 34명으로 가장 많고, 25세 이하 19명, 36-45세 11명, 46-55세 7명, 56세 이상 5명 순입니다.",
  },
  {
    category: "인구통계 분포",
    question: "가장 많은 참여자를 보유한 나이대와 그 비중은?",
    sampleAnswer: "26-35세 연령대가 34명으로 전체 76명 중 약 44.7%를 차지해 압도적으로 가장 큰 비중을 차지합니다.",
  },
  {
    category: "인구통계 분포",
    question: "여성 참여자 비중은 어느 정도인가요?",
    sampleAnswer: "여성은 17명으로 전체의 약 22.4%에 불과해 성별 세부 분석 시 표본 신뢰도에 한계가 있습니다.",
  },
  {
    category: "인구통계 분포",
    question: "전체 데이터에서 남녀 성비는 어떻게 되나요?",
    sampleAnswer: "남성 대 여성 비율은 약 3.5:1로, 남성 참여자가 여성보다 훨씬 많이 수집된 데이터셋입니다.",
  },

  // 2. COVID 상태별 분석
  {
    category: "COVID 상태별 분석",
    question: "COVID 상태별 참여자 수는 어떻게 되나요?",
    sampleAnswer:
      "healthy 66명, resp_illness_not_identified 5명, no_resp_illness_exposed 5명으로 건강군이 약 87%를 차지합니다.",
  },
  {
    category: "COVID 상태별 분석",
    question: "건강하지 않은 참여자의 비율은 얼마나 되나요?",
    sampleAnswer: "건강하지 않은 참여자는 총 10명으로 전체의 약 13.2%에 불과해 클래스 불균형이 심한 데이터셋입니다.",
  },
  {
    category: "COVID 상태별 분석",
    question: "resp_illness_not_identified 상태 참여자는 몇 명인가요?",
    sampleAnswer: "resp_illness_not_identified는 5명뿐으로 표본이 매우 적어 이 클래스의 예측 신뢰도는 상대적으로 낮을 수 있습니다.",
  },
  {
    category: "COVID 상태별 분석",
    question: "healthy와 나머지 두 클래스의 비율 차이는 어느 정도인가요?",
    sampleAnswer: "healthy 66명 대 나머지 10명으로 약 6.6:1이며, 이 불균형 때문에 학습 시 class_weight 보정이 적용됩니다.",
  },
  {
    category: "COVID 상태별 분석",
    question: "건강하지 않으면서 나이가 40세 이상인 참여자는 몇 명인가요?",
    sampleAnswer: "건강하지 않으면서 40세 이상인 참여자는 2명으로, 표본이 매우 적어 일반화에 주의가 필요합니다.",
  },

  // 3. 기저질환/건강 상태
  {
    category: "기저질환/건강 상태",
    question: "당뇨가 있는 참여자는 몇 명인가요?",
    sampleAnswer: "당뇨 보유자는 3명으로 전체의 약 3.9%에 불과해 조사 항목 중 가장 적은 비중을 차지합니다.",
  },
  {
    category: "기저질환/건강 상태",
    question: "흡연자는 전체 중 몇 퍼센트인가요?",
    sampleAnswer: "흡연자는 10명으로 전체 76명 중 약 13.2%를 차지해, 조사된 5개 항목 중 가장 높은 비중을 보입니다.",
  },
  {
    category: "기저질환/건강 상태",
    question: "당뇨와 천식을 동시에 가진 참여자가 있나요?",
    sampleAnswer: "당뇨와 천식을 동시에 보유한 참여자는 1명으로, 복합 질환을 가진 참여자는 극소수에 그칩니다.",
  },
  {
    category: "기저질환/건강 상태",
    question: "기저질환이 2개 이상인 참여자는 몇 명인가요?",
    sampleAnswer: "기저질환을 2개 이상 보유한 참여자는 5명으로 전체의 약 6.6%에 해당합니다.",
  },
  {
    category: "기저질환/건강 상태",
    question: "발열 증상이 있었던 참여자는 몇 명인가요?",
    sampleAnswer: "발열 경험자는 1명으로, 5개 기저질환/증상 항목 중 가장 드문 항목이며 전체의 약 1.3%에 해당합니다.",
  },

  // 4. 지역/국가별 분석
  {
    category: "지역/국가별 분석",
    question: "참여자는 어느 나라에서 가장 많이 왔나요?",
    sampleAnswer: "인도(India)가 70명으로 전체의 약 92%를 차지해 압도적 다수이며, 캐나다 3명, 미국 2명, 아르헨티나 1명이 뒤를 잇습니다.",
  },
  {
    category: "지역/국가별 분석",
    question: "인도 외 국가의 참여자 비율은 얼마나 되나요?",
    sampleAnswer: "인도를 제외한 캐나다·미국·아르헨티나 참여자를 합치면 6명으로 전체의 약 7.9%에 불과해 지역 다양성이 매우 낮은 편입니다.",
  },
  {
    category: "지역/국가별 분석",
    question: "흡연자는 어느 국가 출신이 많나요?",
    sampleAnswer: "흡연자 10명 전원이 인도 국적으로, 흡연 관련 분석은 사실상 인도 표본에만 근거하게 됩니다.",
  },
  {
    category: "지역/국가별 분석",
    question: "국가별 COVID 상태 분포에 차이가 있나요?",
    sampleAnswer: "인도가 70명으로 대다수라 대부분의 COVID 상태 분포가 인도 데이터에 좌우되며, 타 국가는 표본이 너무 적어 비교가 어렵습니다.",
  },
  {
    category: "지역/국가별 분석",
    question: "캐나다·미국·아르헨티나 참여자를 합치면 몇 명인가요?",
    sampleAnswer: "세 국가를 합쳐도 6명으로, 인도 70명에 비하면 매우 작은 규모의 표본입니다.",
  },

  // 5. 복합 조건 통계
  {
    category: "복합 조건 통계",
    question: "여성이면서 기저질환이 있는 참여자는 몇 명인가요?",
    sampleAnswer: "여성 17명 중 기저질환 보유자는 1명으로, 두 조건을 동시에 만족하는 인원은 매우 적습니다.",
  },
  {
    category: "복합 조건 통계",
    question: "healthy이면서 기저질환이 하나도 없는 참여자는 몇 명인가요?",
    sampleAnswer: "healthy 66명 중 기저질환이 전혀 없는 참여자는 52명으로, 데이터셋의 핵심 다수 집단을 형성합니다.",
  },
  {
    category: "복합 조건 통계",
    question: "인도 출신이면서 흡연자인 참여자 비율은?",
    sampleAnswer: "흡연자 10명 전원이 인도 출신이라, 인도 참여자 70명 중 흡연자 비중은 약 14.3%입니다.",
  },
  {
    category: "복합 조건 통계",
    question: "천식과 고혈압을 동시에 가진 참여자가 있나요?",
    sampleAnswer: "조사 결과 천식과 고혈압을 동시에 보유한 참여자는 0명으로, 두 질환이 겹치는 사례는 없었습니다.",
  },
  {
    category: "복합 조건 통계",
    question: "기저질환이 없고 healthy인 참여자의 비중은?",
    sampleAnswer: "기저질환 없는 healthy 참여자는 52명으로 전체 76명 중 약 68.4%를 차지하는 최대 그룹입니다.",
  },
];

export const TEXT2SQL_CATEGORIES = Array.from(new Set(TEXT2SQL_EXAMPLES.map((e) => e.category)));
