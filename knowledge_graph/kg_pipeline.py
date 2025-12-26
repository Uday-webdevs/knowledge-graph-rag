"""Knowledge Graph RAG Pipeline using Graphiti and Neo4j."""

import os
import time
from typing import List, Dict, Any, Optional
from datetime import datetime

from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI


class KnowledgeGraphRAG:
    """Knowledge Graph-based RAG system using Graphiti."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        openai_api_key: str,
        model_name: str = "gpt-4-turbo-preview"
    ):
        """
        Initialize Knowledge Graph RAG system.

        Args:
            neo4j_uri: Neo4j database URI
            neo4j_user: Neo4j username
            neo4j_password: Neo4j password
            openai_api_key: OpenAI API key
            model_name: LLM model to use
        """
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.openai_api_key = openai_api_key
        self.model_name = model_name

        # Initialize Neo4j driver
        self.driver = GraphDatabase.driver(
            neo4j_uri,
            auth=(neo4j_user, neo4j_password)
        )

        # Initialize Graphiti with new API (v0.3.6+)
        from graphiti_core.llm_client import OpenAIClient
        from graphiti_core.llm_client.config import LLMConfig

        llm_config = LLMConfig(
            api_key=openai_api_key,
            model=model_name,
            max_tokens=4096  # GPT-4 Turbo max completion tokens
        )
        llm_client = OpenAIClient(config=llm_config)

        self.graphiti = Graphiti(
            uri=neo4j_uri,
            user=neo4j_user,
            password=neo4j_password,
            llm_client=llm_client
        )

        # Initialize LLM for response generation
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0,
            api_key=openai_api_key
        )

        print("Knowledge Graph RAG initialized")

    def clear_graph(self) -> None:
        """Clear all nodes and relationships from the graph."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("Graph cleared")

    async def add_documents_to_graph(
        self,
        documents: List[str],
        source: str = "api_documentation"
    ) -> None:
        """
        Add documents to the knowledge graph.

        Args:
            documents: List of document chunks
            source: Source identifier for the documents
        """
        print(f"Adding {len(documents)} documents to knowledge graph...")
        start_time = time.time()

        for i, doc in enumerate(documents):
            # Add each document as an episode to Graphiti
            await self.graphiti.add_episode(
                name=f"{source}_chunk_{i}",
                episode_body=doc,
                source_description=f"Document chunk {i} from {source}",
                reference_time=datetime.now(),
                source=EpisodeType.text
            )

            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(documents)} chunks...")

        build_time = time.time() - start_time
        print(f"Knowledge graph built in {build_time:.2f} seconds")

    async def query(self, question: str, max_facts: int = 10) -> Dict[str, Any]:
        """
        Query the knowledge graph.

        Args:
            question: User's question
            max_facts: Maximum number of facts to retrieve

        Returns:
            Dictionary with answer, facts, and metrics
        """
        print(f"\nQuerying Knowledge Graph: {question}")
        start_time = time.time()

        # Search the knowledge graph for relevant facts
        search_results = await self.graphiti.search(
            query=question,
            num_results=max_facts
        )

        retrieval_time = time.time() - start_time

        # Extract facts, entities, and relationships from search results
        # search_results is a list of EntityEdge objects
        facts = []
        entity_uuids = set()
        relationship_facts = []

        for edge in search_results:
            # Extract fact from edge
            if hasattr(edge, 'fact') and edge.fact:
                facts.append(edge.fact)
                relationship_facts.append(edge.fact)  # Store fact text for relationships
            
            # Collect source and target node UUIDs
            if hasattr(edge, 'source_node_uuid') and edge.source_node_uuid:
                entity_uuids.add(edge.source_node_uuid)
            if hasattr(edge, 'target_node_uuid') and edge.target_node_uuid:
                entity_uuids.add(edge.target_node_uuid)

        # Query Neo4j to get entity names from UUIDs
        entities = []
        if entity_uuids:
            with self.driver.session() as session:
                query = """
                MATCH (e:Entity)
                WHERE e.uuid IN $uuids
                RETURN DISTINCT e.name as name
                """
                result = session.run(query, uuids=list(entity_uuids))
                entities = [record["name"] for record in result if record["name"]]

        # Build context from facts
        context = "\n\n".join(facts) if facts else "No relevant information found."

        # Generate answer using LLM
        generation_start = time.time()
        prompt = f"""You are a helpful AI assistant answering questions about rocket science and space exploration.

Use the following knowledge graph facts to answer the question. These facts represent relationships and entities extracted from the documentation.

Knowledge Graph Facts:
{context}

Question: {question}

Provide a comprehensive answer based on the knowledge graph facts. If the facts don't contain enough information, say so.

Answer:"""

        response = self.llm.invoke(prompt)
        answer = response.content

        generation_time = time.time() - generation_start
        total_time = time.time() - start_time

        # Calculate metrics
        num_tokens = len(answer.split())
        num_facts = len(facts)
        num_entities = len(set(entities))
        num_relationships = len(search_results)  # Each edge in search_results is a relationship

        return {
            "answer": answer,
            "facts": facts,
            "entities": list(set(entities)),
            "relationships": relationship_facts,
            "metrics": {
                "query_time": total_time,
                "retrieval_time": retrieval_time,
                "generation_time": generation_time,
                "num_facts": num_facts,
                "num_entities": num_entities,
                "num_relationships": num_relationships,
                "answer_tokens": num_tokens,
                "retrieval_method": "knowledge_graph"
            }
        }

    def get_entity_relationships(self, entity_name: str) -> List[Dict[str, Any]]:
        """
        Get all relationships for a specific entity.

        Args:
            entity_name: Name of the entity

        Returns:
            List of relationships
        """
        with self.driver.session() as session:
            query = """
            MATCH (e:Entity {name: $entity_name})-[r]->(target)
            RETURN e.name as source, type(r) as relationship, target.name as target
            UNION
            MATCH (source)-[r]->(e:Entity {name: $entity_name})
            RETURN source.name as source, type(r) as relationship, e.name as target
            """
            result = session.run(query, entity_name=entity_name)
            return [dict(record) for record in result]

    def get_graph_statistics(self) -> Dict[str, int]:
        """
        Get statistics about the knowledge graph.

        Returns:
            Dictionary with graph statistics
        """
        with self.driver.session() as session:
            # Count nodes
            node_result = session.run("MATCH (n) RETURN count(n) as count")
            num_nodes = node_result.single()["count"]

            # Count relationships
            rel_result = session.run("MATCH ()-[r]->() RETURN count(r) as count")
            num_relationships = rel_result.single()["count"]

            # Count entities
            entity_result = session.run("MATCH (n:Entity) RETURN count(n) as count")
            num_entities = entity_result.single()["count"]

            # Count episodes
            episode_result = session.run("MATCH (n:Episode) RETURN count(n) as count")
            num_episodes = episode_result.single()["count"]

        return {
            "total_nodes": num_nodes,
            "total_relationships": num_relationships,
            "num_entities": num_entities,
            "num_episodes": num_episodes
        }

    def close(self) -> None:
        """Close the Neo4j driver connection."""
        self.driver.close()
        print("Neo4j connection closed")
