import torch
from MAR.MasRouter.mas_router import TaskClassifier, CollabDeterminer, NumDeterminer, RoleAllocation, LLMRouter

print("--- MasRouter 단일 모듈 로드 성공! ---")

in_dim = 384
hidden_dim = 64
max_agent = 6


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"-> 현재 학습 환경: {device}")

# 가짜 데이터 생성 후 Device(GPU)로 이동
dummy_batch = 2
dummy_queries = torch.randn(dummy_batch, in_dim).to(device)
dummy_tasks = torch.randn(3, in_dim).to(device)   
dummy_collabs = torch.randn(4, in_dim).to(device)

try:
    print("\n[1] 개별 클래스 인스턴스화 테스트 중...")
    task_cls = TaskClassifier(input_dim=in_dim, hidden_dim=hidden_dim, temp=0.5, device=device).to(device)
    collab_det = CollabDeterminer(input_dim=in_dim, context_input_dim=in_dim, hidden_dim=hidden_dim, temp=0.8, device=device).to(device)
    num_det = NumDeterminer(input_dim=in_dim, hidden_dim=hidden_dim, max_agent=max_agent, device=device).to(device)
    print(" -> 결함 없음: 파라미터 맞춤 클래스 생성 성공!")
    
    print("\n[2] Forward Pass(데이터 순전파) 테스트 중...")
    
    # Task 분류 테스트
    task_out, task_probs, query_context = task_cls(dummy_queries, dummy_tasks)
    print(f" -> [Task 층] 분류 성공: 선택 인덱스 {task_out.shape}, 확률 {task_probs.shape}")
    
    # Collab 설정 테스트 
    collab_out, collab_probs, collab_context, vae_loss1 = collab_det(dummy_collabs, dummy_queries)
    print(f" -> [Collab 층] 설정 성공: 선택 인덱스 {collab_out.shape}, 확률 {collab_probs.shape}")
    
    # 에이전트 수 결정 테스트 
    num_int, num_float, vae_loss2 = num_det(dummy_queries)
    print(f" -> [Num 층] 수 설정 성공: 인원 정수 {num_int.shape}")
    
    print("\n--- 파이토치(PyTorch) 기본 혈관 구조(인아웃풋) 검증 완벽하게 통과했습니다! ---")
    print("--- (이제 D2AR 난이도 주입 코드만 짜 넣으면 됩니다!) ---")
    
except Exception as e:
    import traceback
    print(f"\n[오류 발생!]: {e}")
    traceback.print_exc()
