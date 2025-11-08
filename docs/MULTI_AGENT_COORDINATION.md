# Multi-Agent Coordination System

## Overview

The Multi-Agent Coordination system enables multiple STEVE-1 agents to collaborate on large-scale building projects. Agents work in parallel while avoiding collisions, sharing resources, and coordinating their actions.

## Architecture

```mermaid
graph TB
    subgraph "Orchestrator Layer"
        CO[Central Orchestrator]
        TA[Task Allocator]
        SC[Spatial Coordinator]
        RC[Resource Coordinator]
    end

    subgraph "Agent 1"
        A1C[Controller]
        A1E[STEVE-1]
        A1M[MineDojo Env]
    end

    subgraph "Agent 2"
        A2C[Controller]
        A2E[STEVE-1]
        A2M[MineDojo Env]
    end

    subgraph "Agent N"
        ANC[Controller]
        ANE[STEVE-1]
        ANM[MineDojo Env]
    end

    subgraph "Shared State"
        WS[World State]
        TS[Task Status]
        RS[Resource Locks]
    end

    CO --> TA
    CO --> SC
    CO --> RC

    TA --> A1C
    TA --> A2C
    TA --> ANC

    SC --> A1C
    SC --> A2C
    SC --> ANC

    RC --> A1C
    RC --> A2C
    RC --> ANC

    A1E --> WS
    A2E --> WS
    ANE --> WS

    A1C --> TS
    A2C --> TS
    ANC --> TS

    RC --> RS
```

## Coordination Strategies

### 1. Spatial Division

Divide the building area into non-overlapping zones.

**Use Case**: Large flat structures (platforms, floors)

**Example**: Building a 16x16 platform with 4 agents

```python
from steve1.world_builder.multi_agent import MultiAgentCoordinator

coordinator = MultiAgentCoordinator(
    num_agents=4,
    mode="spatial_division"
)

# Define building area
area = BoundingBox(
    min_pos=(0, 64, 0),
    max_pos=(16, 64, 16)
)

# Allocate zones (4x4 grid)
zones = coordinator.allocate_spatial_zones(area, num_agents=4)

# zones[0]: (0,64,0) to (8,64,8)    - Agent 1
# zones[1]: (8,64,0) to (16,64,8)   - Agent 2
# zones[2]: (0,64,8) to (8,64,16)   - Agent 3
# zones[3]: (8,64,8) to (16,64,16)  - Agent 4

# Execute
results = coordinator.build(
    goal="build a 16x16 platform of stone",
    zones=zones
)
```

**Advantages**:
- No spatial conflicts
- Parallel execution
- Simple coordination

**Disadvantages**:
- Requires divisible tasks
- May be inefficient for irregular structures

### 2. Task-Based Allocation

Assign different high-level tasks to different agents.

**Use Case**: Complex structures with distinct components

**Example**: Building a house with 3 agents

```python
coordinator = MultiAgentCoordinator(
    num_agents=3,
    mode="task_based"
)

tasks = [
    "gather 64 wood planks",           # Agent 1
    "gather 32 stone blocks",          # Agent 2
    "build walls and roof"             # Agent 3 (waits for 1&2)
]

# Define dependencies
dependencies = {
    "build walls and roof": ["gather 64 wood planks", "gather 32 stone blocks"]
}

results = coordinator.build(
    goal="build a simple house",
    tasks=tasks,
    dependencies=dependencies
)
```

**Advantages**:
- Natural task decomposition
- Handles complex dependencies
- Flexible agent utilization

**Disadvantages**:
- Requires dependency management
- Potential idle time waiting for dependencies

### 3. Hybrid Coordination

Combine spatial and task-based approaches.

**Use Case**: Large complex structures

**Example**: Building a multi-story tower

```python
coordinator = MultiAgentCoordinator(
    num_agents=4,
    mode="hybrid"
)

# Phase 1: Gather materials (task-based)
gather_tasks = [
    "gather stone for foundation",
    "gather wood for floors",
    "gather glass for windows",
    "gather torches for lighting"
]

# Phase 2: Build foundation (spatial division)
foundation_area = BoundingBox((0,64,0), (10,64,10))
foundation_zones = coordinator.allocate_spatial_zones(foundation_area, 4)

# Phase 3: Build floors (task-based with sequential dependency)
floor_tasks = [
    "build floor 1",
    "build floor 2",
    "build floor 3",
    "build floor 4"
]

results = coordinator.build_multi_phase(
    phases=[
        {"type": "task_based", "tasks": gather_tasks},
        {"type": "spatial", "area": foundation_area, "zones": foundation_zones},
        {"type": "task_based", "tasks": floor_tasks, "sequential": True}
    ]
)
```

## Implementation

### MultiAgentCoordinator

```python
from steve1.world_builder.multi_agent import MultiAgentCoordinator
from steve1.world_builder import WorldBuilder

class MultiAgentCoordinator:
    """Coordinates multiple STEVE-1 agents for collaborative building"""

    def __init__(
        self,
        num_agents: int = 2,
        mode: str = "spatial_division",
        collision_avoidance: bool = True,
        min_agent_distance: float = 3.0
    ):
        """
        Initialize multi-agent coordinator

        Args:
            num_agents: Number of agents to coordinate
            mode: Coordination mode (spatial_division, task_based, hybrid)
            collision_avoidance: Enable collision avoidance
            min_agent_distance: Minimum distance between agents (blocks)
        """
        self.num_agents = num_agents
        self.mode = mode
        self.collision_avoidance = collision_avoidance
        self.min_agent_distance = min_agent_distance

        # Create agent instances
        self.agents = [
            WorldBuilder() for _ in range(num_agents)
        ]

        # Shared state
        self.world_state = SharedWorldState()
        self.task_status = SharedTaskStatus()
        self.resource_coordinator = ResourceCoordinator()

    def allocate_spatial_zones(
        self,
        area: BoundingBox,
        num_agents: int
    ) -> List[Zone]:
        """
        Divide area into zones for spatial division

        Args:
            area: Total building area
            num_agents: Number of zones to create

        Returns:
            List of Zone objects
        """
        # Calculate grid dimensions
        total_volume = area.volume()
        volume_per_agent = total_volume / num_agents

        # Create grid (prefer square divisions)
        grid_size = int(num_agents ** 0.5)
        if grid_size * grid_size < num_agents:
            grid_size += 1

        # Calculate zone dimensions
        width = area.width / grid_size
        depth = area.depth / grid_size

        zones = []
        for i in range(num_agents):
            row = i // grid_size
            col = i % grid_size

            min_x = area.min_pos[0] + (col * width)
            min_z = area.min_pos[2] + (row * depth)
            max_x = min_x + width
            max_z = min_z + depth

            zone = Zone(
                id=f"zone_{i}",
                min_pos=(min_x, area.min_pos[1], min_z),
                max_pos=(max_x, area.max_pos[1], max_z),
                assigned_agent=i
            )
            zones.append(zone)

        return zones

    def build(
        self,
        goal: str,
        max_steps: int = 2000,
        **kwargs
    ) -> List[BuildResult]:
        """
        Execute collaborative build

        Args:
            goal: High-level building goal
            max_steps: Maximum steps per agent
            **kwargs: Additional coordination parameters

        Returns:
            List of BuildResult for each agent
        """
        if self.mode == "spatial_division":
            return self._build_spatial(goal, max_steps, **kwargs)
        elif self.mode == "task_based":
            return self._build_task_based(goal, max_steps, **kwargs)
        elif self.mode == "hybrid":
            return self._build_hybrid(goal, max_steps, **kwargs)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _build_spatial(
        self,
        goal: str,
        max_steps: int,
        zones: List[Zone]
    ) -> List[BuildResult]:
        """Execute spatial division build"""
        import asyncio

        async def agent_task(agent_id, zone):
            # Modify goal to include zone constraints
            zone_goal = f"{goal} in area from {zone.min_pos} to {zone.max_pos}"

            # Execute agent task
            result = self.agents[agent_id].build(
                zone_goal,
                max_steps=max_steps
            )

            return result

        # Run all agents in parallel
        loop = asyncio.get_event_loop()
        tasks = [
            agent_task(i, zones[i])
            for i in range(len(zones))
        ]
        results = loop.run_until_complete(asyncio.gather(*tasks))

        return results

    def _build_task_based(
        self,
        goal: str,
        max_steps: int,
        tasks: List[str],
        dependencies: Optional[Dict] = None
    ) -> List[BuildResult]:
        """Execute task-based build"""
        dependencies = dependencies or {}
        results = [None] * len(tasks)
        completed = set()

        def can_start_task(task):
            """Check if task dependencies are satisfied"""
            deps = dependencies.get(task, [])
            return all(dep in completed for dep in deps)

        # Schedule tasks
        import threading

        def execute_task(agent_id, task_id, task_desc):
            # Wait for dependencies
            while not can_start_task(task_desc):
                import time
                time.sleep(1)

            # Execute task
            result = self.agents[agent_id].build(
                task_desc,
                max_steps=max_steps
            )

            results[task_id] = result
            completed.add(task_desc)

        # Start threads for each task
        threads = []
        for i, task in enumerate(tasks):
            agent_id = i % self.num_agents  # Round-robin assignment
            thread = threading.Thread(
                target=execute_task,
                args=(agent_id, i, task)
            )
            threads.append(thread)
            thread.start()

        # Wait for all tasks
        for thread in threads:
            thread.join()

        return results

    def check_collision(self) -> List[Tuple[int, int]]:
        """
        Check for agent collisions

        Returns:
            List of (agent1_id, agent2_id) collision pairs
        """
        if not self.collision_avoidance:
            return []

        collisions = []
        positions = []

        # Get agent positions
        for i, agent in enumerate(self.agents):
            context = agent.controller.state_monitor.current_context
            if context:
                positions.append((i, context.position))

        # Check pairwise distances
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                agent1_id, pos1 = positions[i]
                agent2_id, pos2 = positions[j]

                distance = (
                    (pos1[0] - pos2[0]) ** 2 +
                    (pos1[1] - pos2[1]) ** 2 +
                    (pos1[2] - pos2[2]) ** 2
                ) ** 0.5

                if distance < self.min_agent_distance:
                    collisions.append((agent1_id, agent2_id))

        return collisions

    def resolve_collisions(self):
        """Resolve detected collisions"""
        collisions = self.check_collision()

        for agent1_id, agent2_id in collisions:
            # Simple resolution: pause lower-priority agent
            # Agent with higher ID has lower priority
            pause_agent = max(agent1_id, agent2_id)

            logger.warning(
                f"Collision detected between agents {agent1_id} and {agent2_id}. "
                f"Pausing agent {pause_agent}"
            )

            # Pause agent by making it move away
            context = self.agents[pause_agent].controller.state_monitor.current_context
            # Agent moves in opposite direction
            # Implementation details...

    def get_metrics(self) -> Dict:
        """Get coordination metrics"""
        return {
            "num_agents": self.num_agents,
            "mode": self.mode,
            "agent_metrics": [
                agent.get_metrics() for agent in self.agents
            ],
            "collisions_detected": len(self.check_collision())
        }

    def close(self):
        """Close all agents"""
        for agent in self.agents:
            agent.close()
```

### Resource Coordination

```python
class ResourceCoordinator:
    """Coordinates resource access between agents"""

    def __init__(self):
        self.locks = {}
        self.lock_holders = {}

    def request_resource(
        self,
        agent_id: str,
        resource: str,
        quantity: int,
        timeout: int = 100
    ) -> bool:
        """
        Request exclusive access to resource

        Args:
            agent_id: Requesting agent ID
            resource: Resource name
            quantity: Quantity needed
            timeout: Timeout in steps

        Returns:
            True if granted, False if denied
        """
        if resource in self.locks:
            # Resource locked by another agent
            holder = self.lock_holders[resource]
            if holder != agent_id:
                return False

        # Grant lock
        self.locks[resource] = {
            "agent_id": agent_id,
            "quantity": quantity,
            "timestamp": time.time(),
            "timeout": timeout
        }
        self.lock_holders[resource] = agent_id

        logger.info(f"Resource '{resource}' locked by agent {agent_id}")
        return True

    def release_resource(self, agent_id: str, resource: str):
        """Release resource lock"""
        if resource in self.locks:
            holder = self.lock_holders[resource]
            if holder == agent_id:
                del self.locks[resource]
                del self.lock_holders[resource]
                logger.info(f"Resource '{resource}' released by agent {agent_id}")

    def cleanup_expired_locks(self):
        """Remove expired locks"""
        current_time = time.time()
        expired = []

        for resource, lock in self.locks.items():
            if current_time - lock["timestamp"] > lock["timeout"]:
                expired.append(resource)

        for resource in expired:
            agent_id = self.lock_holders[resource]
            logger.warning(f"Lock expired: {resource} (was held by {agent_id})")
            del self.locks[resource]
            del self.lock_holders[resource]
```

## Usage Examples

### Example 1: Large Platform

```python
from steve1.world_builder.multi_agent import MultiAgentCoordinator

# Build a 32x32 platform with 4 agents
coordinator = MultiAgentCoordinator(num_agents=4, mode="spatial_division")

area = BoundingBox((0, 64, 0), (32, 64, 32))
zones = coordinator.allocate_spatial_zones(area, 4)

results = coordinator.build(
    goal="build a 32x32 platform of stone",
    zones=zones,
    max_steps=1000
)

# Check results
for i, result in enumerate(results):
    print(f"Agent {i}: {result.success}, {result.blocks_placed} blocks")
```

### Example 2: Complex House

```python
# Build a house with 3 agents doing different tasks
coordinator = MultiAgentCoordinator(num_agents=3, mode="task_based")

tasks = [
    "gather 64 wood planks and 32 stone",
    "build foundation and walls",
    "build roof and place door"
]

dependencies = {
    "build foundation and walls": ["gather 64 wood planks and 32 stone"],
    "build roof and place door": ["build foundation and walls"]
}

results = coordinator.build(
    goal="build a house",
    tasks=tasks,
    dependencies=dependencies,
    max_steps=1500
)
```

### Example 3: Multi-Story Building

```python
# Build a 3-story tower with 4 agents
coordinator = MultiAgentCoordinator(num_agents=4, mode="hybrid")

# Phase 1: Gather materials (parallel)
gather_tasks = [
    "gather stone for foundation",
    "gather wood for floors",
    "gather glass for windows",
    "gather torches"
]

# Phase 2: Build foundation (spatial division)
foundation = BoundingBox((0, 64, 0), (10, 65, 10))
foundation_zones = coordinator.allocate_spatial_zones(foundation, 4)

# Phase 3: Build floors (sequential with spatial division per floor)
floor_1_area = BoundingBox((0, 66, 0), (10, 70, 10))
floor_2_area = BoundingBox((0, 71, 0), (10, 75, 10))
floor_3_area = BoundingBox((0, 76, 0), (10, 80, 10))

results = coordinator.build_multi_phase([
    {"type": "task_based", "tasks": gather_tasks, "parallel": True},
    {"type": "spatial", "area": foundation, "goal": "build foundation"},
    {"type": "spatial", "area": floor_1_area, "goal": "build floor 1"},
    {"type": "spatial", "area": floor_2_area, "goal": "build floor 2"},
    {"type": "spatial", "area": floor_3_area, "goal": "build floor 3"}
])
```

## Performance Considerations

### Optimal Agent Count

- **Simple tasks**: 1-2 agents (overhead not worth it)
- **Medium tasks**: 2-4 agents (good parallelization)
- **Large tasks**: 4-8 agents (maximum benefit)
- **Very large tasks**: >8 agents (diminishing returns due to coordination overhead)

### Coordination Overhead

Coordination has overhead. Measure speedup:

```python
import time

# Single agent baseline
start = time.time()
single_result = build("build 16x16 platform", max_steps=2000)
single_time = time.time() - start

# Multi-agent
start = time.time()
multi_results = coordinator.build("build 16x16 platform", max_steps=1000)
multi_time = time.time() - start

speedup = single_time / multi_time
print(f"Speedup: {speedup:.2f}x with {coordinator.num_agents} agents")
```

## Future Enhancements

1. **Dynamic Task Allocation**: Reassign tasks based on progress
2. **Load Balancing**: Balance work across agents in real-time
3. **Communication Protocol**: Agents can request help or share information
4. **Hierarchical Coordination**: Super-agents coordinate groups of sub-agents
5. **Learning-Based Coordination**: Learn optimal coordination strategies

## Limitations

Current limitations:

- Maximum 8 agents (environment/hardware constraints)
- Requires carefully designed tasks for good parallelization
- Collision avoidance is reactive, not predictive
- No agent-to-agent communication
- Resource coordination is simple locking (no negotiation)

## Conclusion

Multi-agent coordination enables significant speedups for large building tasks. Choose the appropriate coordination strategy based on your task structure and complexity.
