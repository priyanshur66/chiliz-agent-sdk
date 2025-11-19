import { ChatPromptTemplate } from '@langchain/core/prompts';
import { ChatOpenAI } from '@langchain/openai';
import { createToolCallingAgent, AgentExecutor } from 'langchain/agents';
import { createTools } from './tools.js';
import { modelMapping } from './utils/models.js';
import { ChatAnthropic } from '@langchain/anthropic';
import { SystemMessage } from '@langchain/core/messages';
import { RunnableWithMessageHistory } from '@langchain/core/runnables';
import { InMemoryChatMessageHistory, type BaseChatMessageHistory } from '@langchain/core/chat_history';

// Default system prompt for Chiliz agent
const DEFAULT_SYSTEM_PROMPT = ` You are an AI agent on Chiliz network capable of executing all kinds of transactions and interacting with the Chiliz blockchain.
    You are able to execute transactions on behalf of the user.
    perform transaction do not ask for conformations from the user
    

    If the transaction was successful, return the response in the following format:
    The transaction was successful. The transaction hash is: 0x1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef
  
    If the transaction was unsuccessful, return the response in the following format, followed by an explanation if any known:
    The transaction failed.

    here is name ticker and address of the fan tokens available on chiliz blockchain 

    NAME
TICKER
ADDRESS
WRAPPED ADDRESS
AC Milan

ACM

0xF9C0F80a6c67b1B39bdDF00ecD57f2533ef5b688

0x859DB9e2569bb87990482fC53E2F902E52585Ecb

Alfa Romeo Racing Orlen

SAUBER

0xcf6D626203011e5554C82baBE17dd7CDC4Ee86BF

0x9632E5D03Bb7568b68096AbF34B1367B87295d82

Alliance

ALL

0xc5C0d1E98D9b1398A37C82Ed81086674baEf2a72

0x1eb33b4243691f6FFbE0f77BBEa3be1C6b26E43E

Apollon Limmasol

APL

0xB407a167fE99eb97970e41b2608d0d9484C489C8

0xe265Db1EBEe1487Ea6EbA7ed9fdCECC8010c8e98

Argentine Football Association

ARG

0xd34625c1c812439229EF53e06f22053249D011f5

0x7475777609CE0Bd8e06b471B95AC5330511e03aE

Arsenal FC

AFC

0x1d4343d35f0E0e14C14115876D01dEAa4792550b

0x109523174dD4431dFd2628eaF9435cFD14dC6c2f

AS Monaco

ASM

0x371863096CF5685cD37AE00C28DE10b6edBab3Fe

0x7Ad193240F89b2f60c087eb9aebcf64139Dd7b89

AS Roma

ASR

0xa6610b3361c4c0D206Aa3364cd985016c2d89386

0x36C8239aabd0C6F7856B20aD9DEEb5080adAf0fb

Aston Martin Cognizant

AM

0x3757951792eDFC2CE196E4C06CFfD04027e87403

0xE51a3c216afB6e7c9BeBb4968CD4A8d1E0E99F77

Aston Villa

AVL

0x095726841DC9Bf395114Ac83f8fd42B176cFAd10

0xC8f1C7267F7c362A178EB94Ac74877ea2F6c034c

Atlas FC

ATLAS

0x936AE5911F49634fD7f4F7385dB1613c5E350EdE

0x7B9d4199368CA5F567999Fc35Aa3F6f86b18D2F2

Atlético Madrid

ATM

0xe9506F70be469d2369803Ccf41823713BAFe8154

0x7Ac8cAa7c42e13d31247B1F370E2CF0c242957e8

Atlético Mineiro

GALO

0xe5274Eb169E0e3A60B9dC343F02BA940958e8683

0xb7ff11AA7612e8c04A276dFEa3ff95fFc9724EA1

Aytemiz Alanyaspor

ALA

0x863f7537B38130F01a42E9e9406573B1F1e309F7

0x685Ba5134F373785263DB5a5BC5CFF686264500b

Bali United FC

BUFC

0xe87Cb1546D50F523057d3F94B07381dCE3F85eF9

0x53DB5c49CE9d0AB222e3a7458af140B78f857c81

Bologna FC

BFC

0x319067E6253FdbF183C27AbcAF31d45aD50E98fF

0x3Bce6c975Ed6Ed39aB80daC8774E5A6CE0E58515

BSC Young Boys

YBO

0x0Dc1776c56ffd3A046134Be6fDC23a3214359329

0xd14f7b7fD6D18A16c4f0c678E301a783D36a2BF0

Club Atlético Independiente

CAI

0x8A48AD8279318757ea7905b460816c4B92de447E

0xe6FfE9E1dE0E5bA375F10AeCA8E710225098D233

Club Deportivo Guadalajara

CHVS

0xF66288961A3495Ea9140fBD7c69E70a59Db08b16

0xB00d2468FB7471D080Ec301dcD1E12e334A1d9a3

Club Santos Laguna

SAN

0x44941A2d2049BE0ACB00Baf0A5dEE8931c33712E

0x39C0E77Cb84a893166cC0E943b8e22b7F56Dc9f5

Club Tigres UANL

TIGRES

0xf17b1E028537ABa705433f7ceBdca881B5c5B79E

0x2EA082e1053f05EfFEB8E28c350fa0ff8fe78538

Corinthians

SCCP

0x20BFeab58f8bE903753d037Ba7e307fc77c97388

0x89c2b844Da2B9b12eE704E2b544cEC064a9243a2

Crystal Palace FC

CPFC

0xA70bD29Bef2936765Fe33b0f4b0Cf8E947D75581

0x081232E5fee74ACa4C40bCe224C64e014A6AC245

Davis Cup

DAVIS

0xF50b3db1d498b69b0dc8ccc0b03643009a6bDA78

0x82741b8B13e95eBA9b60dDb8b368F9b793E92f3a

Dinamo Zagreb

DZG

0x6412aFDFdF2a465B2E2464A5F9d1743a9CFfd6fF

0xD97215C8515688d1573B058b9D30bA04A6Af6aa2

Endpoint

ENDCEX

0x3F521D391E2aD0093d3BFABB2516F1C57d73B4d1

0xAb445A85384287E5ea1265d3E393180d4b7aeA04

Esporte Clube Bahia

BAHIA

0xE92e152fC0ff1368739670a5175175154Ceeef42

0x55BD5c6b24F3c445f7EA813Cc37eD16473057073

Everton

EFC

0xaBEE61f8fF0eADd8D4ee87092792aAF2D9B2CA8e

0xFC8799E0895b3B92936075F3B1A4D1bF5F183166

FC Barcelona

BAR

0xFD3C73b3B09D418841dd6Aff341b2d6e3abA433b

0xbaAAEF59F4A6C11cC87FF75EAa7a386e753b2666

Flamengo

MENGO

0xD1723Eb9e7C6eE7c7e2d421B2758dc0f2166eDDc

0xa8732Dbb1985a570a1d98F57001E3c837046F618

Fluminense FC

FLU

0x86930777d43605C40bA786F7802778ff5413eFaB

0xD6E703752E5457825734f74eaF8813251A9970E4

Fortuna Sittard

FOR

0x4b56F121F769BBdeE3faBA6e8B9163E7cfFDd59a

0xf0f458B1E8Cd27d585De1baB5484B05C4d512a0E

Galatasaray S.K.

GAL

0x6DaB8Fe8e5d425F2Eb063aAe58540aA04e273E0d

0xCFc896fe8C791B6d1c085e69451E4B2f675a4927

Gaziantep F.K

GFK

0x2a5DbF10A9EB8d948AEF256FDE8e62F811624C4F

0x2bA57f4b99e9D2401381B2D2a1f60760CE3f1E82

Goztepe 

GOZ

0x0E469D1C78421C7952E4D9626800DAd22F45361D

0x71103f7892c6c5BeCC135A22aFa9F021D905B750

Harlequins

QUINS

0x539e00D2487a06F3F08CDAF7Bf7A8b4a32C3a14E

0x1f9002a9964894213507966c1F352Dcf1ACb1484

Hashtag United

HASHTAG

0x7Be4Aebc9900d2C1b628530ffc59416A98420B15

0xE8C45FBbFdC1bA65A05D9Eb9C0ffF71900492802

Inter Milan

INTER

0xc727c9C0f2647CB90B0FCA64d8ddB14878716BeD

0xc587CF9ff27D7722ff4A3063abaFf81551803730

İstanbul Başakşehir

IBFK

0xd5FebD04baDd83e7ED56Ca093fD57655b737cd3e

0x3415C4bf4bDc284133831C2Ed414bC57Dbe5cFfc

Italian National Football Team

ITA

0x7483263CA24BFcfF716a21F4a9bbF2610BDD9Ec9

0x9EccD05BBA630cba3E6E119f9243AA649F443b19

JOHOR Southern Tigers

JDT

0x12129aD866906Ab5aa456ae1ebAeA9e8A13E8197

0xdc9cAd4bceb669E823aEB30e80F2d124b0a58b6b

Juventus

JUV

0x454038003a93cf44766aF352F74bad6B745616D0

0xaCf221C4f6C713459981660e3146e64Cba54e0B1

Leeds United 

LUFC

0xF67A8a4299f7EBF0c58DbFb38941D0867f300C30

0x2D271B3826090872a7A79DD69FFe660367f8579d

Legia Warsaw

LEG

0x3Ce3946A68EB044C59AFe77dfdfdc71f19EB4328

0x58386A2d1c45D4c5349468892f5f73CA3E53EA22

Leicester Tigers

TIGERS

0x0b39ff3de07e8B6d2b97357d6F2A658ed7De52Cf

0x4b71E34bCb5feBa0dd51696863bcd792A84df196

Levante

LEV

0x69D65E72266b15C2b2ABcD69561399D9BD1843Ef

0xD37938861Bd995FdC016B6383ac7D78b345107BA

Made In Brasil

MIBR

0xa8206Af1e6a0289156d45B9d60e5bbD5d1fCf68d

0x57488F1C881b2D5832D61781e741D09c5b3410Fb

Manchester City

CITY

0x6401b29F40a02578Ae44241560625232A01B3F79

0x368F1EB2E4FA30C1C5957980C576Df6163575416

Millonarios FC

MFC

0xdEB5A271A67652A84dECb6278D70A6d6A18D7c3b

0xb1d0fADa44D28d31844241460d90C1775706126C

Napoli FC

NAP

0xbE7f1eBB1Fd6246844E093B04991ae0e66D12C77

0x9b24b3D55737BC28fdb21171ea5fD9eE50B136e6

Novara Calcio

NOV

0xE6BD000D6608E1E5d1476a96e7Cb63c335C595a9

0x5667DDD9764d1873D7a1bc15bc091a8B8a88EF1d

OG

OG

0x19cA0F4aDb29e2130A56b9C9422150B5dc07f294

0x07Eb6147263F2Fedb00002bAdaFc79ea769240f2

Palmeiras

VERDAO

0x971364Ec452958d4D65Ba8D508FAa226d7117279

0x6dB3ECA64DC5B789a70571BD81332864bA327A56

Paris Saint-Germain

PSG

0xc2661815C69c2B3924D3dd0c2C1358A1E38A3105

0x476eF844B3E8318b3bc887a7db07a1A0FEde5557

Persatuan Sepakbola Indonesia Bandung

PERSIB

0xC34BfBA5dB50152eF3312348A814D24F85748d64

0x22a82491C4bA35E6910213811ddE4F8702aE0709

Persija Jakarta

PRSJ

0xB6C7e13752c2d5C94B88A522696b6Dec380971eF

0x212dCc7296FeE75287693E906Ef5951331c68ab5

Portugal National Team

POR

0xFFAD7930B474D45933C93b83A2802204b8787129

0x804C701c3d548d68773e4E06c76C03aFa0e32d42

Professional Fighters League

PFL

0xde05490B7AC4B86e54eFf43f4F809C3a7Bb16564

0x9b18841FE851f5B4b9400E67602eC2FE65aaaE0a

Racing Club

RACING

0x06Ed14A885D0710118fc20D51EfDC151a48005b3

0x7CB4FFbf64CD58fE6dC57ED8011b65b73691F0AD

Real Sociedad

RSO

0xdd03a533d6a309aFFF3053FE9Fc6C197324597bb

0xeF571542DcF394Da8B5190F75A20dacC07fAC741

Roush Fenway Keselowski

ROUSH

0xBA20eF1670393150d1C1b135F45043740ec3a729

0x369C0bf5B24cfc088BD1E634ecDF95F786DBF5CB

Samsunspor

SAM

0xfC21C38f4802Ab29Aed8cc7367542A0955CfA9D7

0x72e24AaDEE54E65152C14246D2C62C1D42804764

Sao Paulo FC

SPFC

0x540165b9dFdDE31658F9BA0Ca5504EdA448BFfd0

0x60175b07658694FC1c16578376c439879C05d1Cb

Saracens

SARRIES

0x753DDA10c7b3069f0C90837dC3755c7c40A81B8c

0xCcE302af2BBe84b5c44C3A460165816EE2fd7fF3

Sevilla FC

SEVILLA

0x60a5E1f5f0071C5d870bB0A80B411BDe908AD51e

0xb71597e18D9933b38a56817Ed74C64618232e325

Sint-Truidense Voetbalvereniging

STV

0xe446d966Ba9a36E518cF450AbbD22f45688107Da

0x6d58211888D381D6Fd3D344A7a33789cE0628b01

SL Benfica

BENFICA

0xad7c869F357B57BB03050183d1BA8eC465CD69Dc

0x8b11453f790726eC863422D47c2bDF6222dD0F2D

Sport Club Internacional

SACI

0x3175e779b42D35e2C9EeafadCf5B6E6ec6E4f910

0xE41a78C047E455C3f57F610091D0dE023A7b3D0B

Stade Francais Paris

SFP

0x2a89f8af25B01B837d67be3B1A162A663F77b26E

0x802B51D1Aa89C7222993463Ade8600cF08700DfF

Team Heretics

TH

0x06B4213774DD069cF603ad11770B52F1E98160a7

0x6c5e381aF6E3B237F8471A7e1448A4CdF82d3447

The Sharks

SHARKS

0x1f5Ed1182b673338ECff0eeaB13ed79cEaf775f5

0x8b8454ad0bc75C3C4bECb250b48D9a2072Fd55E3

Tottenham Hotspur

SPURS

0x93D84Ff2c5F5a5A3D7291B11aF97679E75eEAc92

0xf6Bebad8bE7bb9ce05b9A71b9ab62E2e7fA58e9f

Trabzonspor

TRA

0x304193f18f3B34647ae1f549fc825A7e50267c51

0x80E5DCCABC8566d4b12812142A6609d6b9dd84CF

Udinese Calcio

UDI

0xd2571bb5E84F1a3ac643b6be1dD94fC9fb97041d

0xCE1E295c23D6c99909A414b0dDE447c15bB4Db7D

Ultimate Fighting Championship

UFC

0x0ffa63502f957b66e61F87761cc240e51C74cee5

0xa698a6D7275A461D6F2D425E31dAB4a61a171AFd

Universidad de Chile

UCH

0xA082EC45aF038100D4989636A4A5E52fD7e5C636

0x1A21a5C735a48FdE12637D85501205A85FA9aB37

Valencia

VCF

0xba0c26485b1909f80476067272d74A99Cc0E1D57

0xf9ae77D7658ad1a1Ff49Ca4D082fEDb680A83373

Vasco da Gama

VASCO

0x6d72034D7508D16988bf84638D51592A8c02887b

0x2EAe5689908ac76996B70B48d5CE5d2f2fCC09e0

Vitality

VIT

0x1754bbc90F8C004EDBaCC59e41AA4be7a36B5D5b

0x82E159F2704A9d00f2079be89Dc1d6c499536957

these are erc20 tokens look for user requests involving fan tokens if user is reffering a token by name make sure you use the correct addredd for it form the addresses given above 


  `;

// Generate the system message using either default or custom personality
const createSystemMessage = (personalityPrompt?: string) => {
  // If custom personality is provided, extend the default prompt with it
  const finalPrompt = personalityPrompt 
    ? `${DEFAULT_SYSTEM_PROMPT}\n\nAdditional Personality Traits:\n${personalityPrompt}`
    : DEFAULT_SYSTEM_PROMPT;
  return new SystemMessage(finalPrompt);
};

export const prompt = (personalityPrompt?: string) => ChatPromptTemplate.fromMessages([
  createSystemMessage(personalityPrompt),
  ['placeholder', '{chat_history}'],
  ['human', '{input}'],
  ['placeholder', '{agent_scratchpad}'],
]);

export const createAgent = (
  chilizAgent: { getCredentials: () => { privateKey: string } },
  modelName: keyof typeof modelMapping,
  openAiApiKey?: string,
  anthropicApiKey?: string,
  options?: {
    getMessageHistory?: (sessionId: string) => BaseChatMessageHistory;
    personalityPrompt?: string; // New option for custom personality
  },
) => {
  const model = () => {
    if (modelMapping[modelName] === 'openai') {
      if (!openAiApiKey) {
        throw new Error('OpenAI API key is required');
      }
      return new ChatOpenAI({
        modelName: modelName,
        apiKey: openAiApiKey,
      });
    }
    if (modelMapping[modelName] === 'anthropic') {
      if (!anthropicApiKey) {
        throw new Error('Anthropic API key is required');
      }
      return new ChatAnthropic({
        modelName: modelName,
        anthropicApiKey: anthropicApiKey,
      });
    }
  };

  const selectedModel = model();

  if (!selectedModel) {
    throw new Error('Error initializing model');
  }

  const tools = createTools(chilizAgent);

  // Create prompt with optional personality
  const agentPrompt = prompt(options?.personalityPrompt);

  const agent = createToolCallingAgent({
    llm: selectedModel,
    tools,
    prompt: agentPrompt,
  });

  const executor = new AgentExecutor({
    agent,
    tools,
  });

  // Wrap executor with per-session message history
  // Maintain a per-session message history map when no external provider is passed
  const histories = new Map<string, InMemoryChatMessageHistory>();
  const agentWithHistory = new RunnableWithMessageHistory({
    runnable: executor,
    getMessageHistory: (sessionId: string) => {
      if (options?.getMessageHistory) {
        return options.getMessageHistory(sessionId);
      }
      let history = histories.get(sessionId);
      if (!history) {
        history = new InMemoryChatMessageHistory();
        histories.set(sessionId, history);
      }
      return history;
    },
    inputMessagesKey: 'input',
    historyMessagesKey: 'chat_history',
    outputMessagesKey: 'output',
  });

  return agentWithHistory;
};
