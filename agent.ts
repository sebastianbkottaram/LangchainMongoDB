//import { ChatOpenAI } from "@langchain/openai";
//import { AzureChatOpenAI } from "@langchain/openai";
//import { ChatDeepSeek } from "@langchain/deepseek";
import { ChatGroq } from "@langchain/groq"
import { AIMessage, BaseMessage, HumanMessage } from "@langchain/core/messages";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { StateGraph } from "@langchain/langgraph";
import { Annotation } from "@langchain/langgraph";
import { tool } from "@langchain/core/tools";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { MongoDBSaver } from "@langchain/langgraph-checkpoint-mongodb";
import { MongoDBAtlasVectorSearch } from "@langchain/mongodb";
import { MongoClient } from "mongodb";
import { z } from "zod";
import "dotenv/config";

export async function callAgent(client: MongoClient, query: string, thread_id: string) {
  // Define the MongoDB database and collection
  const dbName = "hr_database";
  const db = client.db(dbName);
  const collection = db.collection("employees");
const GraphState = Annotation.Root({
  messages: Annotation<BaseMessage[]>({
    reducer: (x, y) => x.concat(y),
  }),
});
  const executeQuery = async (embedding:[], n: number) => {
    try {
        const client = new MongoClient(process.env.MONGODB_URI as string);
        const database = client.db("hr_database");
        const coll = database.collection("employees");
        const agg = [
            {
              '$vectorSearch': {
                'index': 'vector_index',
                'path': 'embedding',
                'queryVector': embedding,
                'numCandidates': 150,
                'limit': n
              }
            }, {
              '$project': {
                '_id': 0,
                'pageContent': 1,
                'score': {
                  '$meta': 'vectorSearchScore'
                }
              }
            }
          ];
        const result = await coll.aggregate(agg).toArray();
        return result

    } catch(error) {
        console.log("Error while querying:", error)
    }
  }

  const fetchEmbeddings = async (query: string) => {
    const apiUrl = "https://api.voyageai.com/v1/embeddings";
    const apiKey = process.env.VOYAGEAI_API_KEY;
    const requestBody = {
      input: query,
      model: "voyage-3.5",
    };
    let retries = 3;
    let delay = 1000;
    for (let attempt = 0; attempt < retries; attempt++) {
      try {
        const response = await fetch(apiUrl, {
          method: "POST",
          headers: {
            Authorization: `Bearer ${apiKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify(requestBody),
        });
        if (response.status === 429) {
          console.warn(`VoyageAI rate limit hit, retrying in ${delay}ms...`);
          await new Promise(res => setTimeout(res, delay));
          delay *= 2;
          continue;
        }
        if (!response.ok) {
          throw new Error(`Error: ${response.status} ${response.statusText}`);
        }
        const data = await response.json();
        return data.data[0].embedding;
      } catch (error) {
        if (attempt === retries - 1) {
          console.error("Error while fetching embedding after retries:", error);
          return null;
        }
      }
    }
    return null;
  };

  const employeeLookupTool = tool(
   async ({ query, n = 10 }) => {
     console.log("Employee lookup tool called");
     const embedding = await fetchEmbeddings(query);
     if (!embedding) {
      console.error("No embedding returned, skipping MongoDB query.");
      return JSON.stringify({ error: "Embedding fetch failed or rate limited." });
    }
     const response = await executeQuery(embedding, n)
     const result = JSON.stringify(response)
     return result;
   },
   {
     name: "employee_lookup",
     description: "Gathers employee details from the HR database",
     schema: z.object({
       query: z.string().describe("The search query"),
       n: z.number().optional().default(10).describe("Number of results to return"),
     }),
   }
  );

  const tools = [employeeLookupTool];
  const toolNode = new ToolNode<typeof GraphState.State>(tools);

// NOTE: All OpenAI API key references are removed. This agent is configured for OpenRouter only.
const model = new ChatGroq({
   apiKey: process.env.GROK_API_KEY, // Ensure this is set in your environment
   model: "openai/gpt-oss-120b"
}).bindTools(tools);

async function callModel(state: typeof GraphState.State) {
  const prompt = ChatPromptTemplate.fromMessages([
    [
      "system",
      `You are a helpful AI assistant, collaborating with other assistants. Use the provided tools to progress towards answering the question. If you are unable to fully answer, that's OK, another assistant with different tools will help where you left off. Execute what you can to make progress. If you or any of the other assistants have the final answer or deliverable, prefix your response with FINAL ANSWER so the team knows to stop. You have access to the following tools: {tool_names}.\n{system_message}\nCurrent time: {time}.`,
    ],
    new MessagesPlaceholder("messages"),
  ]);
  const formattedPrompt = await prompt.formatMessages({
    system_message: "You are helpful HR Chatbot Agent.",
    time: new Date().toISOString(),
    tool_names: tools.map((tool) => tool.name).join(", "),
    messages: state.messages,
  });
  const result = await model.invoke(formattedPrompt);
  return { messages: [result] };
}
function shouldContinue(state: typeof GraphState.State) {
  const messages = state.messages;
  const lastMessage = messages[messages.length - 1] as AIMessage;
  if (lastMessage.tool_calls?.length) {
    return "tools";
  }
  return "__end__";
}
const workflow = new StateGraph(GraphState)
  .addNode("agent", callModel)
  .addNode("tools", toolNode)
  .addEdge("__start__", "agent")
  .addConditionalEdges("agent", shouldContinue)
  .addEdge("tools", "agent");

const checkpointer = new MongoDBSaver({ client, dbName });
const app = workflow.compile({ checkpointer });

const finalState = await app.invoke(
  {
    messages: [new HumanMessage(query)],
  },
  { recursionLimit: 15, configurable: { thread_id: thread_id } }
);
console.log(finalState.messages[finalState.messages.length - 1].content);
return finalState.messages[finalState.messages.length - 1].content;


}
